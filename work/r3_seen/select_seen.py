#!/usr/bin/env python3
"""10/29 r3pa の暗記の判定に使う「学習した課題」の一覧を、Mac で作り直した r3pa の配合(work/r3_seen/mix_r3pa)から選ぶ。

公式の pipeline は エピソード i = init i・seed 42+i(rollout.py:190、environment.py の get_perturbed_init_states は乱数なし)。
π の練習プールも collect_dpo の既定 seed0=42・init_off 0 なので、学習データの init 0〜3 は採点の init と同じ番号。
  S = init 0〜3 を seed 200〜203 で(学習の seed とは別)。学習した init(S 学習済み)と、集めたが学習に入らなかった init(S 未学習 = π が失敗した等)が混ざる
  F = init 40〜43(どのプールも集めていない)。Objects Layout は init が 1 つ(compe/t1/register.py)なので F から除く
選び方(事前に決める): 採点の 6 カテゴリ(言語は除く)で、init 0〜3 のうち学習済みが 1〜3 個 = π が init 0〜3 で成功も失敗もした課題
(全部成功・全部失敗の課題は対が動かず時間の無駄)。カテゴリごとに --per 個を固定の乱数で。
usage: select_seen.py <mix dir> --per 8 --out-s work/r3_seen/seen_r3pa_S.txt --out-f work/r3_seen/seen_r3pa_F.txt --table work/r3_seen/seen_r3pa_table.json
"""
import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

GRADED = ["Background Textures", "Light Conditions", "Robot Initial States", "Sensor Noise", "Camera Viewpoints", "Objects Layout"]


def init_of(m, i, e):
    io, s0 = int(m.get("init_off") or 0), m.get("seed0")
    return io + (int(e["seed"]) - int(s0) if s0 is not None and e.get("seed") is not None else i)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mix"); ap.add_argument("--pools", default="work/r3_seen/stubs")
    ap.add_argument("--per", type=int, default=8); ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--out-s", required=True); ap.add_argument("--out-f", required=True); ap.add_argument("--table", required=True)
    a = ap.parse_args()
    mix = Path(a.mix)
    trained = defaultdict(lambda: defaultdict(int))   # tid -> init -> 学習の重み(多重度の合計)
    cat_of = {}
    for g in json.load(open(mix / "GROUPS.json")):
        for name, idxs in json.load(open(mix / g / "SELECT.json")).items():
            m = json.loads(str(np.load(mix / g / name, allow_pickle=True)["meta"]))
            cat_of[m["task_id"]] = m.get("category")
            for i, mult in idxs.items():
                e = m["episodes"][int(i)]
                trained[m["task_id"]][init_of(m, int(i), e)] += int(mult)
    # 集めた全エピソード(学習に入らなかった失敗も)
    coll = defaultdict(lambda: defaultdict(list))   # tid -> init -> [成功(非衝突)]
    for pool in sorted(Path(a.pools).iterdir()):
        for f in sorted(pool.glob("*.npz")):
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
            if m["task_id"] not in trained:
                continue
            for i, e in enumerate(m["episodes"]):
                coll[m["task_id"]][init_of(m, i, e)].append(bool(e["success"]) and not e["collided"])
    rows = {}
    for tid, tr in trained.items():
        c = cat_of[tid]
        ol = "_add_" in tid or "_level" in tid
        ti = sorted(tr); ci = sorted(coll[tid])
        rows[tid] = {"cat": c, "ol": ol, "trained_inits": ti, "trained_w": sum(tr.values()), "collected_inits": ci,
                     "coll_succ_0_3": [int(any(coll[tid].get(k, []))) for k in range(4)] if not ol else None,
                     "trained_0_3": [int(k in tr) for k in range(4)] if not ol else None,
                     "max_init": max(ci) if ci else -1}
    by = defaultdict(list); why = Counter()
    for tid, r in sorted(rows.items()):
        if r["cat"] not in GRADED:
            why[(r["cat"], "採点外カテゴリ")] += 1; continue
        if r["max_init"] >= 40:
            why[(r["cat"], "init 40 以上を集めた")] += 1; continue
        if r["ol"]:   # init は 1 つ(init_off + seed − seed0 の番号は違っても同じ場面): seed 違いで成功も失敗もした課題
            outs = [x for v in coll[tid].values() for x in v]
            ok = 0 < sum(outs) < len(outs)
        else:
            k = sum(r["trained_0_3"]); ok = 1 <= k <= 3
        if not ok:
            why[(r["cat"], "init 0〜3 が全部学習済み/全部未学習")] += 1; continue
        by[r["cat"]].append(tid)
    rng = random.Random(a.seed); pick = []
    for c in GRADED:
        xs = by.get(c, []); rng.shuffle(xs); got = sorted(xs[:a.per]); pick += got
        print(f"  {c}: 配合の課題 {sum(1 for r in rows.values() if r['cat'] == c)}・候補 {len(xs)} → {len(got)}", file=sys.stderr)
    for (c, w), n in sorted(why.items()):
        print(f"    除外 {c}: {w} {n}", file=sys.stderr)
    Path(a.out_s).write_text("\n".join(pick) + "\n")
    Path(a.out_f).write_text("\n".join(t for t in pick if not rows[t]["ol"]) + "\n")
    json.dump({"picked": pick, "rows": {t: rows[t] for t in pick}, "n_mix_tasks": len(rows)}, open(a.table, "w"), indent=1)
    print(f"  S {len(pick)} 課題 → {a.out_s} / F {sum(1 for t in pick if not rows[t]['ol'])} 課題 → {a.out_f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
