#!/usr/bin/env python3
"""採取後に、生成器の修正を採取済み npz へ反映する(2026-09-09)。

採取の実行中に gen_t3_bench.py を 3 点直した:
  * 複合タスクで置き場の句が後続の節を飲み込む("the top drawer of the cabinet **and close it**")
  * 前置詞を BDDL 名でなく順方向の指示文から反転("in" → "out of")
  * E の行き先の自己参照("トレイから出してトレイに置く")と、同型物体の曖昧さ("the plate" → "the right plate")

このうち**前 2 つは言語だけ**なので貼り替えれば済む。3 つ目は **goal が変わる**ので、
そのタスクのデモは別のタスクの軌跡になっている。落とす。

使い方: venv/bin/python work/refresh_pool_instr.py --pool work/pool_t3_broad --bddl work/t3_pool/train
"""
from __future__ import annotations
import argparse, json, re, shutil
from pathlib import Path
import numpy as np

LANG = re.compile(r"\(:language\s+(.*?)\)\s*\n", re.S)
GOAL = re.compile(r"\(:goal.*?\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", re.S)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="work/pool_t3_broad")
    ap.add_argument("--bddl", default="work/t3_pool/train")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pool, bd = Path(a.pool), Path(a.bddl)
    drop = pool / "dropped"; drop.mkdir(exist_ok=True)
    n_ok = n_lang = n_drop = n_miss = 0
    for f in sorted(pool.glob("*.npz")):
        stem = f.stem[:-5] if f.stem.endswith("__off") else f.stem
        bp = bd / f"{stem}.bddl"
        if not bp.exists():
            print(f"  ✗ bddl 無し {stem[:60]}"); n_miss += 1; continue
        text = bp.read_text()
        new_lang = " ".join(LANG.search(text).group(1).split())
        new_goal = GOAL.search(text).groups()
        d = dict(np.load(f, allow_pickle=True))
        meta = json.loads(str(d["meta"]))
        old_lang = meta.get("instruction", "")
        old_goal = tuple(meta.get("goal", new_goal))
        if old_goal != new_goal:
            print(f"  ✗ goal が変わった → 落とす {stem[:56]}  {old_goal} → {new_goal}")
            if not a.dry: shutil.move(str(f), drop / f.name)
            n_drop += 1; continue
        if old_lang == new_lang:
            n_ok += 1; continue
        meta["instruction"] = new_lang
        meta["goal"] = list(new_goal)
        d["meta"] = json.dumps(meta)
        if not a.dry:
            np.savez_compressed(f, **d)
        print(f"  ↻ {stem[:52]}\n      旧: {old_lang[:88]}\n      新: {new_lang[:88]}")
        n_lang += 1
    print(f"\n★ そのまま {n_ok} / 指示を貼り替え {n_lang} / 落とした {n_drop} / bddl 無し {n_miss}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
