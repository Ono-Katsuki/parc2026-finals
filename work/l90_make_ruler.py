#!/usr/bin/env python3
"""LIBERO-90 の物差し l90r を作る(2026-09-29)。基タスク 1 つにつき変種 1 つ、カテゴリは輪番。

  --stage cand : 静止で壊れない基タスク(l90_validate の Clean 結果で 1mm 以下)に T1/T2 の 5 カテゴリを
                 輪番で割り当て、変種の候補を基タスクごとに 2 つ書く(→ l90_validate.py で検査)
  --stage pick : 候補の検査結果から、静止 1mm 以下かつ明るさ --min-bright 以上の先頭を採用して
                 work/evalcfg/l90r_tasks.txt を書く。静止で壊れる基タスクは l90_unsolvable_base.txt へ

Objects Layout は変種を作っていないので入らない(T2 の 4 カテゴリ中 3 つ + T1 の 2 つ)。
物差しの id は学習データから除外する(replay_fast --exclude / rp_pick --exclude)。
"""
import argparse
import collections
import json
import random
from pathlib import Path

R = Path(__file__).resolve().parents[1]
CATS = ["Light Conditions", "Background Textures", "Camera Viewpoints", "Robot Initial States", "Sensor Noise"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cand", "pick"], required=True)
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc_l90.json"))
    ap.add_argument("--clean", default=str(R / "work/evalcfg/l90_validate_clean.json"))
    ap.add_argument("--cand", default=str(R / "work/evalcfg/l90r_cand.txt"))
    ap.add_argument("--cand-val", default=str(R / "work/evalcfg/l90r_cand_validate.json"))
    ap.add_argument("--out", default=str(R / "work/evalcfg/l90r_tasks.txt"))
    ap.add_argument("--min-bright", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=20260929)
    a = ap.parse_args()
    (suite, items), = json.load(open(a.tc)).items()
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for t in items:
        base = t["name"].split("_view_")[0]
        for suf in ("_light_", "_table_", "_tb_"):
            if suf in base:
                base = base.split(suf)[0]
        by[base][t["category"]].append(t["name"])

    clean = {r["task_id"]: r for r in json.load(open(a.clean))}
    broken = sorted(b for b, r in clean.items() if r.get("error") or r.get("max_disp", 0) > 1e-3)
    ok = sorted(b for b in by if b in clean and b not in broken)
    print(f"基タスク {len(by)} / 静止検査済み {len(clean)} / 静止で壊れる {len(broken)} / 使う {len(ok)}")

    if a.stage == "cand":
        rng = random.Random(a.seed)
        order = ok[:]; rng.shuffle(order)
        cand = []
        for i, b in enumerate(order):
            cat = CATS[i % len(CATS)]
            cand += rng.sample(by[b][cat], 2)
        Path(a.cand).write_text("\n".join(cand) + "\n")
        (R / "work/evalcfg/l90_unsolvable_base.txt").write_text("\n".join(broken) + ("\n" if broken else ""))
        print(f"候補 {len(cand)} → {a.cand} / 静止で壊れる基タスク → work/evalcfg/l90_unsolvable_base.txt")
        return 0

    val = {r["task_id"]: r for r in json.load(open(a.cand_val))}
    cand = [l.strip() for l in open(a.cand) if l.strip()]
    chosen, seen, drop = [], set(), collections.Counter()
    for n in cand:
        base = n.split("_view_")[0]
        for suf in ("_light_", "_table_", "_tb_"):
            if suf in base:
                base = base.split(suf)[0]
        if base in seen:
            continue
        r = val.get(n, {})
        if r.get("error"):
            drop["env 失敗"] += 1; continue
        if r.get("max_disp", 1) > 1e-3:
            drop["静止で 1mm 超"] += 1; continue
        if r.get("bright", 0) < a.min_bright:
            drop["暗すぎる"] += 1; continue
        chosen.append(n); seen.add(base)
    Path(a.out).write_text("\n".join(chosen) + "\n")
    cat_of = {t["name"]: t["category"] for t in items}
    print(f"物差し {len(chosen)} タスク → {a.out}  落とした候補: {dict(drop)}")
    print("カテゴリ別:", dict(collections.Counter(cat_of[n] for n in chosen)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
