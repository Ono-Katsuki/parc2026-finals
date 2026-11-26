#!/usr/bin/env python3
"""案①の候補を数える：**物体が最初から別の物体の上にある**順方向タスクを探す。

## なぜこれが要るか
失敗した順方向デモを「逆方向デモ」として再ラベルできるのは、
**そのタスクの物体が最初から別の物体の上に載っている**場合だけ。

    机 → 皿 のタスクが失敗して机に落ちる  →「机→机」。逆方向ではない
    皿 → 籠 のタスクが失敗して机に落ちる  →「皿→机」= 逆方向デモそのもの

BDDL の (:init ...) を読めば、再生しなくても候補数が分かる。
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent

# (On A B) を拾う。B が *_region で終わるものは「面の上」＝机や棚の領域
_ON = re.compile(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", re.I)
_INTEREST = re.compile(r"\(:obj_of_interest(.*?)\)", re.S)


def init_relations(bddl: Path) -> list[tuple[str, str]]:
    txt = bddl.read_text()
    m = re.search(r"\(:init(.*?)\n\s*\)\s*\n\s*\(:goal", txt, re.S)
    if not m:
        return []
    return [(a, b) for a, b in _ON.findall(m.group(1))]


def main() -> int:
    import json
    import sys
    sys.path.insert(0, str(R))
    # プールのタスク一覧
    pool = {json.loads(str(np.load(f, allow_pickle=True)["meta"]))["task_id"]
            for f in sorted((R / "work/pool_pi05").glob("*.npz"))}
    print(f"プール {len(pool)} タスク")

    # LIBERO-plus の bddl を全部引く
    roots = list((Path.home() / "dev/LIBERO-plus").rglob("*.bddl"))
    by_stem: dict[str, Path] = {}
    for p in roots:
        by_stem.setdefault(p.stem, p)
    print(f"BDDL {len(by_stem)} 種")

    # 摂動サフィックスを剥がして素のタスク名に寄せる
    strip = re.compile(r"_(table|light|view|noise|init|initstate)[_0-9].*$")
    on_object, on_surface, unknown = [], [], []
    for t in sorted(pool):
        stem = t
        p = by_stem.get(stem) or by_stem.get(strip.sub("", stem))
        if p is None:
            unknown.append(t); continue
        rel = init_relations(p)
        # ★ 対象物（:obj_of_interest）だけを見る。妨害物がどこに載っていても関係ない
        interest = set(_INTEREST.findall(p.read_text()) and
                       re.findall(r"[A-Za-z0-9_]+", _INTEREST.search(p.read_text()).group(1))
                       if _INTEREST.search(p.read_text()) else [])
        # ★ 除外するのは「机そのもの」。戸棚の天面や棚は逆方向の起点になる
        #   （T3 例題「棚の上から本を下ろして机に戻す」）
        def is_surface(b: str) -> bool:
            b = b.lower()
            return ("table" in b and "region" in b) or b.startswith("floor_") \
                   or b.endswith("_table_center") or "main_table" in b
        objs = [(a, b) for a, b in rel
                if a in interest and not is_surface(b)]
        (on_object if objs else on_surface).append((t, objs))

    base = lambda t: strip.sub("", t)
    print(f"\n★ 対象物が「机以外の上」から始まるタスク : {len(on_object)}"
          f"（素タスク {len({base(t) for t, _ in on_object})} 種）")
    print(f"面（机・棚の領域）の上から始まる     : {len(on_surface)}")
    print(f"BDDL が引けなかった                  : {len(unknown)}")

    if on_object:
        c = Counter(b for _, objs in on_object for _, b in objs)
        print("\n何の上に載っているか（上位）:")
        for k, v in c.most_common(10):
            print(f"  {k:28} {v:4} タスク")
        print("\n例:")
        for t, objs in on_object[:5]:
            print(f"  {t[:64]}")
            print(f"      {objs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
