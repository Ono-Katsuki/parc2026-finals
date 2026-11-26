#!/usr/bin/env python3
"""Track3 の逆転タスクを **型ごとに同数** 生成する。

## なぜ作り直すか
work/gen_reverse_bddl.py は「順方向ゴール (On X Y) を入れ替える」方式だった。
これだと **元データの件数比をそのまま引き継ぐ**：

    akita_black_bowl ← plate   51 件（配布例題に無い型）
    red_coffee_mug   ← plate    2 件（★配布例題にある型）
    white_yellow_mug ← plate_2  1 件（★配布例題にある型）
    yellow_book      ← 二段棚    1 件（★配布例題にある型）

`red_coffee_mug ← plate` の順方向タスクが 2 件しか無いためで、
**試験に出ている型ほど手薄**という配分になっていた。

## 直し方
その型の順方向タスクが 2 件でも、**その物体と置き場が両方あるシーンは
数百の摂動違いで存在する**。同じ入替を別のシーン変種に書き込めば型ごとに同数作れる。
順方向ゴールに存在しない組合せ（例: ケチャップを戸棚の上から下ろす）も同様に作れる。
→ `--kinds all` で (物体 × 置き場) の実在組合せ 240 通りまで広げられる。

## 配布 T3 に合わせる点
- `(:obj_of_interest ...)` は **物体と置き場の 2 つ**（配布 4 件すべてこの形）。
  ここを間違えると置き場が衝突判定の対象に入り、触れた瞬間に 0 点のデモになる。
- トレイのような容器は `(In X Y_contain_region)`（配布の alphabet_soup がこの形）。
"""
from __future__ import annotations

import argparse, re, sys
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work"))
from gen_reverse_bddl import article, preposition, is_table_surface, _SEC, _LANG, _ON

_HOLDER_WORDS = ("plate", "bowl", "tray", "basket", "cabinet", "shelf",
                 "rack", "stove", "caddy")


def scene_parts(text: str):
    """可動物体・置き場・init の (On X Y) を返す。"""
    objs = []
    mo = re.search(r"\(:objects(.*?)\n\s*\)", text, re.S)
    if mo:
        # ★ BDDL は `plate_1 plate_2 - plate` と 1 行に複数書ける。
        #   " - " の左を 1 個の名前として読むと plate_2 が丸ごと消える
        #   （配布例題の white_yellow_mug ← plate_2 が生成できなかった原因）。
        objs = [n for l in mo.group(1).strip().splitlines() if l.strip()
                for n in l.strip().split(" - ")[0].split()]
    fixt = []
    mf = re.search(r"\(:fixtures(.*?)\n\s*\)", text, re.S)
    if mf:
        fixt = [n for l in mf.group(1).strip().splitlines() if l.strip()
                for n in l.strip().split(" - ")[0].split()]
    # 置き場: 備品に紐づく領域（机以外）＋ 容器になりうる物体そのもの
    holders = {}
    # ★ 名前に region を含むものだけ拾うと **top_side 系を落とす**。
    #   配布例題が使う wooden_cabinet_1_top_side / wooden_two_layer_shelf_1_top_side は
    #   region という語を含まない。(:target X) を持つ領域はすべて置き場候補にする。
    for m in re.finditer(r"\(([a-z0-9_]+)\s*\n\s*\(:target ([A-Za-z0-9_]+)\)", text):
        reg, tgt = m.group(1), m.group(2)
        if "table" in tgt.lower():
            continue
        holders[f"{tgt}_{reg}"] = tgt
    for o in objs:
        base = re.sub(r"_\d+$", "", o)
        if any(w in base for w in _HOLDER_WORDS):
            holders[o] = o
    mi = _SEC["init"].search(text)
    init_on = re.findall(r"\((?:On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)",
                         mi.group(1), re.I) if mi else []
    return objs, fixt, holders, init_on


def make(text: str, obj: str, holder: str, holder_base: str) -> tuple[str, str] | None:
    mi = _SEC["init"].search(text)
    mg = _SEC["goal"].search(text)
    if not (mi and mg):
        return None
    init_body = mi.group(1)
    home = next((b for a, b in re.findall(
                     r"\((?:On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)",
                     init_body, re.I)
                 if a == obj and is_table_surface(b)), None)
    if home is None:          # 机の上から始まっていない＝逆転の行き先が無い
        return None
    # 容器なら In / 面なら On（配布 T3 の alphabet_soup が In 形）
    pred = "In" if f"{holder}".endswith("_contain_region") else "On"
    new_init = re.sub(rf"\((?:On|In)\s+{re.escape(obj)}\s+{re.escape(home)}\s*\)",
                      f"({pred} {obj} {holder})", init_body, count=1)
    out = text[:mi.start(1)] + new_init + text[mi.end(1):]
    mg2 = _SEC["goal"].search(out)
    out = out[:mg2.start(1)] + f"\n    (And (On {obj} {home}))\n" + out[mg2.end(1):]
    # ★ 置き場を obj_of_interest に入れる（配布 4 件すべてこの形）。
    #   入れないと置き場が衝突判定の対象になり、触れた瞬間に 0 点のデモになる。
    out = re.sub(r"\(:obj_of_interest(.*?)\n(\s*)\)",
                 f"(:obj_of_interest\n    {obj}\n    {holder_base}\n  )", out, count=1, flags=re.S)
    lang = (f"take {article(obj)} {preposition(holder)} {article(holder)} "
            f"and put it back on the table")
    out = _LANG.sub(f"(:language {lang})\n", out, count=1)
    return out, lang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / "dev/LIBERO-plus/libero/libero/bddl_files"))
    ap.add_argument("--out", default=str(R / "work/t3_bal"))
    ap.add_argument("--per-kind", type=int, default=20)
    ap.add_argument("--kinds", choices=["observed", "all"], default="observed")
    ap.add_argument("--max-kinds", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0,
                    help="★ 学習に使ったのと **別のシーン変種** を選ぶ。"
                         "同じ型で未知のタスクを作り、汎化を測る評価セットにする")
    a = ap.parse_args()

    files = sorted(Path(a.src).rglob("*.bddl"))
    print(f"順方向 BDDL {len(files)} 件を走査")

    # 順方向ゴールに実在する型（observed 用）
    observed = set()
    # 型 -> その型を書き込めるファイル群
    cand: dict[tuple, list] = defaultdict(list)
    for p in files:
        t = p.read_text()
        objs, fixt, holders, init_on = scene_parts(t)
        mg = _SEC["goal"].search(t)
        if mg:
            # ★ On だけ見ると **トレイ型（In X Y_contain_region）を落とす**。
            #   配布例題の alphabet_soup がこの形。
            for pred in (r"\(On\s+", r"\(In\s+"):
                for x, y in re.findall(pred + r"([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)",
                                       mg.group(1), re.I):
                    if not is_table_surface(y):
                        observed.add((x, y))
        home_ok = {o for o, b in init_on if is_table_surface(b)}
        for o in objs:
            if o not in home_ok:
                continue
            for h, hb in holders.items():
                if h == o or hb == o:
                    continue
                cand[(o, h)].append((p, hb))

    kinds = sorted(cand)
    if a.kinds == "observed":
        kinds = [k for k in kinds if k in observed]
    if a.max_kinds:
        kinds = kinds[:a.max_kinds]
    print(f"型 {len(kinds)} 通り x 1型あたり {a.per_kind} 件 を目標")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    per_kind_made = {}
    for (o, h) in kinds:
        srcs = cand[(o, h)]
        # ★ 先頭から取ると同じシーンの摂動違いばかりになる。等間隔で間引く。
        if len(srcs) > a.per_kind:
            idx = [round(i * (len(srcs) - 1) / (a.per_kind - 1)) for i in range(a.per_kind)] \
                  if a.per_kind > 1 else [0]
            if a.offset:
                # 等間隔の格子を半歩ずらす＝学習で選んだ変種と重ならない
                idx = [min(len(srcs) - 1, i + a.offset) for i in idx]
            srcs = [srcs[i] for i in sorted(set(idx))]
        made = 0
        for p, hb in srcs:
            r = make(p.read_text(), o, h, hb)
            if r is None:
                continue
            txt, lang = r
            name = f"rev_{o}__{h}__{p.stem}"[:150]
            (out / f"{name}.bddl").write_text(txt)
            made += 1; n_ok += 1
        per_kind_made[(o, h)] = made
    print(f"→ {out}  {n_ok} 件")
    thin = [(k, v) for k, v in sorted(per_kind_made.items()) if v < a.per_kind]
    print(f"目標に届かなかった型 {len(thin)}/{len(kinds)}")
    for k, v in thin[:10]:
        print(f"   {k[0]:24s} ← {k[1]:40s} {v} 件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
