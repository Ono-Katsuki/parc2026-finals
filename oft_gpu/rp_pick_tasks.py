#!/usr/bin/env python3
"""Runpod 収集(runpod_collect.sh r08)の**順位付きタスク一覧**を作る。

    python oft_gpu/rp_pick_tasks.py --tc work/evalcfg/tc.json --cat "Objects Layout" \
        --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt \
        --exclude-csv work/eval7/eval_set_7cat.csv \
        --must work/evalcfg/t2boost_tasks.txt --out /tmp/rank_objects.txt

出力は 1 行 1 task_id。**先頭から順に取れば偏らない**ように並べてある:
  1. --must に載っていて除外に当たらないもの(基タスクでラウンドロビン)
  2. 残り全部を「基タスク → 摂動 id」の 2 段でラウンドロビン(seed 固定の shuffle)
ソート順の先頭から採ると 1 種類の基タスクに偏る(過去の罠)。chain は先頭から K 件ずつ
切って収集し、成功本数が目標に届くまで次の K 件へ進む。

除外(物差しは変えない原則):
  --exclude       物差し: 1 行 1 task_id(t2_tasks / t1_ruler)
  --exclude-csv   物差し: task_id 列を持つ csv(eval7 の評価セット)
  --exclude-base  物差しの id と**基タスクが同じで同カテゴリ**のタスクも落とす(既定 ON。
                  id 完全一致だけだと「除外 0 件・内容一致 91%」になった T3 の轍)。
                  基タスクが全滅するカテゴリ(Camera は物差し 10 件で 40 種中…)は chain 側で
                  RP_EXCL_BASE=0 にして id 一致だけにする。結果は必ずログで読む
  --dedupe        既存プール(pool_oft 等)の task_id。**id 一致だけ**で落とす(基タスクは落とさない。
                  同じ基タスクの別 init/別摂動は新しいデータなので採る)
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

STRIP = re.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                   r"|_level\d+_sample\d+|_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$"
                   r"|_noise_\d+$")
# 摂動 id: Sensor は末尾の _noise_N が本体(前に _view_0_0_100_0_0_initstate_0 が必ず付く)ので
# noise → add/level → view の順で見る
PERT = [re.compile(r"(_noise_\d+)$"), re.compile(r"(_add_\d+|_level\d+_sample\d+)"),
        re.compile(r"(_view_[\d_]+_initstate_\d+)")]


def base_of(tid: str) -> str:
    return STRIP.sub("", tid)


def pert_of(tid: str) -> str:
    for rx in PERT:
        m = rx.search(tid)
        if m:
            return m.group(1)
    return ""


def rr(groups: dict, rng: random.Random) -> list:
    """{基タスク: [task_id...]} をラウンドロビンで平らにする。各群内は shuffle 済みとする。"""
    keys = sorted(groups)
    rng.shuffle(keys)
    out, i = [], 0
    while any(groups[k] for k in keys):
        k = keys[i % len(keys)]; i += 1
        if groups[k]:
            out.append(groups[k].pop())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc", required=True, help="task_classification.json ({suite: [{name, category}]})")
    ap.add_argument("--cat", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--exclude-csv", action="append", default=[])
    ap.add_argument("--exclude-base", type=int, default=1)
    ap.add_argument("--dedupe", action="append", default=[], help="既存プールの task_id(id 一致だけで除外)")
    ap.add_argument("--must", default="", help="優先して先頭に置くタスク(1 行 1 id。カテゴリ外は無視)")
    ap.add_argument("--gap-json", default="", help="{カテゴリ: {基タスク: 採用本数}}(work/gap_counts.py)。与えると薄い基タスクから先に並べる(順位 = 本数 + そのタスク内の何本目か)")
    ap.add_argument("--gap-target", type=int, default=40, help="この本数未満の基タスクは試行数に関わらず先頭群")
    ap.add_argument("--gap-per-base", type=int, default=6, help="gap 順のとき、先頭ブロックに入れる基タスクあたりの本数上限")
    ap.add_argument("--skip-base", default="", help="基タスク名(1 行 1 つ、_moved は畳む)。解きようのないタスクを候補から外す")
    ap.add_argument("--seed", type=int, default=20260905)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tc = json.load(open(a.tc))
    cands = [it["name"] for its in tc.values() for it in its if it["category"] == a.cat]
    excl_ids = set()
    for f in a.exclude:
        p = Path(f)
        if p.is_file():
            excl_ids |= {l.strip() for l in p.read_text().splitlines() if l.strip()}
    for f in a.exclude_csv:
        p = Path(f)
        if p.is_file():
            excl_ids |= {r["task_id"] for r in csv.DictReader(p.open()) if r.get("task_id")}
    cat_of = {it["name"]: it["category"] for its in tc.values() for it in its}
    excl_base = {base_of(t) for t in excl_ids if cat_of.get(t) == a.cat} if a.exclude_base else set()
    dedupe = set()          # task_id の集合(list ファイル)
    dedupe_stem = set()     # プールの npz 名(拡張子抜き)の集合(ディレクトリ)
    for f in a.dedupe:
        p = Path(f)
        if p.is_file():
            dedupe |= {l.strip() for l in p.read_text().splitlines() if l.strip()}
        elif p.is_dir():
            # ★ 09/28: ディレクトリを渡すと黙って空になり、既収集タスクを毎 pass 選び直して
            #   収集器側で 60〜97% が「既にあり」になっていた。collect_dpo.out_path と同じ
            #   命名(task_id[:72] + "_" + sha1[:8])で照合する
            dedupe_stem |= {q.name[:-4] for q in p.glob("*.npz")}
    if dedupe_stem:
        import hashlib
        def _stem(t):
            return f"{t[:72]}_{hashlib.sha1(t.encode()).hexdigest()[:8]}"
        dedupe |= {t for t in cands if _stem(t) in dedupe_stem}

    n0 = len(cands)
    n_id = sum(1 for t in cands if t in excl_ids)
    n_base = sum(1 for t in cands if t not in excl_ids and base_of(t) in excl_base)
    n_dup = sum(1 for t in cands if t not in excl_ids and base_of(t) not in excl_base and t in dedupe)
    keep = [t for t in cands if t not in excl_ids and base_of(t) not in excl_base and t not in dedupe]
    fold = lambda b: re.sub(r"_moved$", "", b)
    skip_base = set()
    if a.skip_base and Path(a.skip_base).is_file():
        skip_base = {fold(l.strip()) for l in Path(a.skip_base).read_text().splitlines() if l.strip()}
    n_skip = sum(1 for t in keep if fold(base_of(t)) in skip_base)
    keep = [t for t in keep if fold(base_of(t)) not in skip_base]

    must = set()
    if a.must and Path(a.must).is_file():
        must = {l.strip() for l in Path(a.must).read_text().splitlines() if l.strip()}
    rng = random.Random(a.seed)
    g1, g2 = defaultdict(list), defaultdict(list)
    for t in keep:
        (g1 if t in must else g2)[base_of(t)].append(t)
    for g in (g1, g2):
        for k in g:
            rng.shuffle(g[k])
    if a.gap_json and Path(a.gap_json).is_file():
        # ★ 薄いセルから: 各基タスクの既存本数 + その基タスク内で何本目か、の小さい順(make_mix のラウンドロビンと同じ考え)
        gap = json.load(open(a.gap_json)).get(a.cat, {})
        def _sa(k):  # (採用, 試行)。旧形式(数値)も読む
            g = gap.get(fold(k), 0)
            return (int(g.get("succ", 0)), int(g.get("att", 0))) if isinstance(g, dict) else (int(g), 0)
        scored = []; n_hope = 0
        for k, ts in g2.items():
            su, at = _sa(k)
            if at >= 40 and su == 0:   # 試行 40 本以上で成功 0 = 自己収集では埋まらない(人手側の仕事)。候補から外す
                n_hope += 1; continue
            c0 = su + at / 20.0       # 失敗の試行も少しだけ数える(09/29: 1/4 だと試行 220/成功 40 のセルが成功 90 のセルより後ろに沈み、40 で止まった。成功 0 の張り付きは上の 40+/0 除外で防ぐ)
            # ★ 09/29: 目標未満のセルは試行が多くても常に先頭群(試行 220/成功 35 のセルが成功 60 のセルの後ろに沈み止まっていた)
            if su < int(a.gap_target): c0 -= 10000
            for j, t in enumerate(ts):
                scored.append((c0 + j, rng.random(), t))
        # 1 pass の先頭に同じ基タスクが並びすぎないよう、基タスクあたり MAX_PER_BASE 本までを先に、残りは後ろへ
        per_base_max = int(a.gap_per_base); first, rest = [], []; seen_b = Counter()
        for _, _, t in sorted(scored):
            b = fold(base_of(t))
            (first if seen_b[b] < per_base_max else rest).append(t); seen_b[b] += 1
        ranked = rr(g1, rng) + first + rest
        n_thin = sum(1 for k in g2 if _sa(k)[0] < int(a.gap_target))
        print(f"  gap 順: 採用 {a.gap_target} 本未満の基タスク {n_thin} 種を先頭に / 試行 40+ で成功 0 の基タスク {n_hope} 種を除外")
    else:
        ranked = rr(g1, rng) + rr(g2, rng)

    Path(a.out).write_text("\n".join(ranked) + ("\n" if ranked else ""))
    kinds_b = Counter(base_of(t) for t in ranked)
    kinds_p = Counter(pert_of(t) for t in ranked)
    print(f"[{a.cat}] 候補 {n0} → 物差し id 除外 {n_id} / 物差し基タスク除外 {n_base} "
          f"/ 既存プール重複 {n_dup} / 解けない基タスク {n_skip} → 採用 {len(ranked)} (must 先頭 {len([t for t in ranked if t in must])})")
    if not ranked:
        print("  ★ 採用 0 件。--exclude-base 0 を検討(chain: RP_EXCL_BASE=0)")
        return 2
    print(f"  基タスク {len(kinds_b)} 種(最小 {min(kinds_b.values()) if kinds_b else 0} / 最大 "
          f"{max(kinds_b.values()) if kinds_b else 0}) / 摂動 id {len(kinds_p)} 種")
    head = ranked[:40]
    print(f"  先頭 40 件の基タスク種類: {len(set(base_of(t) for t in head))} / 摂動 id 種類: "
          f"{len(set(pert_of(t) for t in head))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
