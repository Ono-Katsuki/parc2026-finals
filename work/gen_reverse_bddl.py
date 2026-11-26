#!/usr/bin/env python3
"""順方向 LIBERO タスクの BDDL から、Track3 型の**逆転タスク**を機械生成する。

    python work/gen_reverse_bddl.py --limit 20 --out work/t3_gen

## 変換の根拠（配布された T3 例題から特定）
```
順方向  :init (On mug  mug_init_region)   :goal (On mug  plate_1)
T3逆転  :init (On mug  plate_1)           :goal (On mug  mug_init_region)
```
**init と goal を入れ替えるだけ。**目標領域は元の BDDL に既に定義されているので
新規に領域を定義する必要が無い。運営もこの作り方をしている（T3 例題の目標領域名が
`..._init_region` のままである点が根拠）。

## 何を作るか
`(:goal ... (On X Y) ...)` の Y が**物体**（領域でない）の組だけを対象にする。
Y が領域の場合は「机の上を動かすだけ」で逆転にならない。
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

# ★ 籠/トレイ型は (In X Y)。採取側(reverse_harvest)は両対応なのに生成側が On だけを
#   見ており、225本の指示を貼り替えられなかった(実測 2026-08-30)。述語を揃える。
_ON = re.compile(r"\((?:On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)")
_SEC = {s: re.compile(rf"\(:{s}(.*?)\n(\s*)\)\s*\n", re.S) for s in ("init", "goal")}
_LANG = re.compile(r"\(:language\s+(.*?)\)\s*\n", re.S)


def is_table_surface(name: str) -> bool:
    """机そのもの（＝逆転タスクの**行き先**）だけを除外する。

    ★ 棚の天面・戸棚・コンロは**起点になりうる**（配布 T3 例題に
      「棚の上から本を下ろして机に戻す」がある）。region という語だけで
      弾くと、これらを取りこぼして「皿からマグ」ばかりになる。
    """
    n = name.lower()
    if n.startswith("floor_"):
        return True
    # 「〜_table_〜_region」「main_table〜」は机の面
    return ("table" in n and "region" in n) or "main_table" in n or n.endswith("_table_center")


# 領域名 → 自然な英語。BDDL の識別子をそのまま出すと
# "the flat stove 1 cook region" のような不自然な指示になる。
_PLACE_WORDS = {
    "flat_stove": "the stove", "wooden_cabinet": "the cabinet",
    "wine_rack": "the wine rack", "shelf": "the shelf",
    "tray": "the tray", "basket": "the basket", "plate": "the plate",
    "akita_black_bowl": "the black bowl", "white_bowl": "the white bowl",
}


def article(obj: str) -> str:
    """porcelain_mug_1 → 'the porcelain mug' / 領域名は自然な語に丸める。"""
    n = re.sub(r"_\d+(_[a-z_]+)?$", "", obj)          # 末尾の連番と領域接尾辞を落とす
    n = re.sub(r"_(top|cook|side|region|init)(_.*)?$", "", n)
    for k, v in _PLACE_WORDS.items():
        if n.startswith(k):
            return v
    return "the " + n.replace("_", " ").strip()


def preposition(holder: str) -> str:
    """棚・戸棚は 'off the top of'、トレイ・籠は 'out of'、皿は 'off'。"""
    h = holder.lower()
    if "tray" in h or "basket" in h or "bowl" in h:
        return "out of"
    if "cabinet" in h or "shelf" in h or "rack" in h:
        return "off the top of"
    return "off"



# ★ 公式T3の言語は**必ず空間参照を含む**("in front of the ketchup" / "on the left" /
#   "behind the other two mugs")。自作245件は 0% だった(実測 2026-08-30)。
#   目標領域がどこかを言語が指定しないと、方策は運ぶ方向を決められない。
#   BDDL の (:ranges) に机上の2D座標があるので、そこから空間句を作る。
#   座標系は領域名の方向語から実測で決めた: **x大=手前(front) / y小=左(left)**。
_RE_REGION = re.compile(
    r"\(([a-z0-9_]+)\s*\n\s*\(:target\s+(\w+)\)\s*\n\s*\(:ranges\s*\(\s*\n?\s*\(([-\d.eE ]+)\)", re.S)


def region_centers(text: str) -> dict:
    """★ 領域は (:regions) では素の名前で宣言されるが、(:init)/(:goal) では
    置き面の名前を前置して参照される(akita_..._init_region → kitchen_table_akita_..._init_region)。
    両方の綴りを鍵にしないと引けない(実測でここを外して空間句が全部落ちた)。"""
    out = {}
    for name, target, rng in _RE_REGION.findall(text):
        v = [float(x) for x in rng.split()]
        if len(v) == 4:
            c = ((v[0] + v[2]) / 2, (v[1] + v[3]) / 2)
            out[name] = c
            out[f"{target}_{name}"] = c
    return out


def spatial_phrase(text: str, goal_region: str, obj: str) -> str:
    """目標領域を、最も近い別の物体を基準にした句で表す。作れなければ空文字。"""
    cen = region_centers(text)
    if goal_region not in cen:
        return ""
    gx, gy = cen[goal_region]
    mi = _SEC["init"].search(text)
    if not mi:
        return ""
    # init の (On A B) から、対象以外の物体とその領域中心を集める
    marks = []
    for a_, b_ in _ON.findall(mi.group(1)):
        if a_ == obj or b_ not in cen:
            continue
        if article(a_) == article(obj):     # 同語の物体は基準にしない(曖昧になる)
            continue
        cx, cy = cen[b_]
        marks.append((((cx - gx) ** 2 + (cy - gy) ** 2) ** 0.5, a_, cx, cy))
    if not marks:
        return ""
    d, name, cx, cy = min(marks)
    if d < 0.06:
        return f"next to {article(name)}"
    dx, dy = gx - cx, gy - cy          # 基準物体から見た目標の向き
    if abs(dx) >= abs(dy):
        return f"{'in front of' if dx > 0 else 'behind'} {article(name)}"
    return f"to the {'right' if dy > 0 else 'left'} of {article(name)}"


def make_reverse(text: str) -> tuple[str, str] | None:
    """逆転 BDDL と、その言語指示を返す。対象が無ければ None。"""
    mi, mg = _SEC["init"].search(text), _SEC["goal"].search(text)
    if not (mi and mg):
        return None
    init_body, goal_body = mi.group(1), mg.group(1)

    # goal の (On/In X Y) で Y が物体のものを探す = 「X を Y の上/中に置く」
    # ★ 述語(On/In)も保つ。籠型の init に On を書くと元の意味とずれる
    gm_all = re.findall(r"\((On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)",
                        goal_body, re.I)
    cand = [(x, y, pr) for pr, x, y in gm_all if not is_table_surface(y)]
    if not cand:
        return None
    obj, holder, pred = cand[0]

    # init から X の元の置き場所を拾う
    src = [(a, b) for a, b in _ON.findall(init_body) if a == obj]
    if not src:
        return None
    home = src[0][1]

    # ★ 入れ替え: init は「X は Y の上」、goal は「X は元の領域」
    new_init = re.sub(rf"\((?:On|In)\s+{re.escape(obj)}\s+{re.escape(home)}\s*\)",
                      f"({pred} {obj} {holder})", init_body, count=1)
    new_goal = f"\n    (And (On {obj} {home}))\n"

    out = text
    out = out[:mi.start(1)] + new_init + out[mi.end(1):]
    mg2 = _SEC["goal"].search(out)
    out = out[:mg2.start(1)] + new_goal + out[mg2.end(1):]

    # ★ 対象と置き場が同じ語になる型(black bowl の上の black bowl 等)は 6% あり、
    #   "take the black bowl out of the black bowl" という無意味な指示になっていた。
    hold_txt = article(holder)
    if hold_txt == article(obj):
        hold_txt = hold_txt.replace("the ", "the other ", 1)
    sp = spatial_phrase(text, home, obj)
    lang = (f"take {article(obj)} {preposition(holder)} {hold_txt} "
            f"and put it back on the table" + (f" {sp}" if sp else ""))
    out = _LANG.sub(f"(:language {lang})\n", out, count=1)
    return out, lang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / "dev/LIBERO-plus/libero/libero/bddl_files"))
    ap.add_argument("--out", default="work/t3_gen")
    ap.add_argument("--limit", type=int, default=20)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # 摂動サフィックスの付いていない素の BDDL だけを種にする
    files = [p for p in sorted(Path(a.src).rglob("*.bddl"))
             if not re.search(r"_(table|light|view|noise|initstate)[_0-9]", p.stem)]
    print(f"素の BDDL {len(files)} 件を走査")

    # ★ 全件走査して (掴む物体, 起点) の組ごとに上限を設ける。
    #   ファイル名順に先頭から採ると、シーンと物体が偏る（実測: 皿からマグが97%）
    import random, re as _re
    from collections import Counter
    rng = random.Random(2026)
    cands = []
    skipped = 0
    for p in files:
        r = make_reverse(p.read_text())
        if r is None:
            skipped += 1
            continue
        txt, lang = r
        m = _re.search(r"take (.+?) (?:off the top of|out of|off) (.+?) and", lang)
        key = (m.group(1), m.group(2)) if m else ("?", "?")
        cands.append((p, txt, lang, key))
    rng.shuffle(cands)
    per = max(1, a.limit // max(1, len({k for *_, k in cands})))
    seen = Counter()
    made = 0
    for p, txt, lang, key in cands:
        if made >= a.limit:
            break
        if seen[key] >= per:
            continue
        seen[key] += 1
        (out / f"rev_{p.stem}.bddl").write_text(txt)
        if made < 6:
            print(f"  → {lang}")
        made += 1
    print(f"\n生成 {made} 件 / 対象外 {skipped} 件（goal が机の面＝机の上を動かすだけ）")
    print(f"(掴む物体, 起点) の組: {len(seen)} 種 / 1組あたり上限 {per}")
    for k, v in seen.most_common(10):
        print(f"    {k[0][:22]:24} ← {k[1][:22]:24} {v:3}")
    print(f"出力 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
