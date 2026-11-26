#!/usr/bin/env python3
"""既存の逆転BDDLの :language だけを公式スタイル(空間参照つき)に書き換える。

タスク(init/goal/領域)は一切変えないので、旧セットとの比較可能性を保ったまま
「指示だけを直した」対照が作れる。学習データ側は relabel_instructions.py で
既に貼り替え済みで、**評価側だけ古い指示のまま**という食い違いを解消する。

    python work/relabel_bddl_lang.py --src work/t3_holdout --out work/t3_holdout_v2
"""
from __future__ import annotations
import argparse, re, shutil, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work"))
from gen_reverse_bddl import spatial_phrase, _SEC, _ON, _LANG  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    n = added = 0
    for p in sorted(src.glob("*.bddl")):
        t = p.read_text()
        n += 1
        g = _SEC["goal"].search(t)
        gm = _ON.findall(g.group(1)) if g else []
        lm = _LANG.search(t)
        if not gm or not lm:
            shutil.copy(p, out / p.name)
            continue
        obj, goal_region = gm[0]
        lang = " ".join(lm.group(1).split())
        # ★ 対象と置き場が同じ語になる型(6%)は "take the black bowl out of the black bowl"
        #   という無意味な指示になっている。置き場側に "other" を入れて曖昧さを消す。
        mm = re.match(r"(take the )(.+?)( (?:out of|off the top of|off) the )(.+?)( and .*)$", lang)
        if mm and mm.group(2).strip() == mm.group(4).strip():
            lang = f"{mm.group(1)}{mm.group(2)}{mm.group(3)}other {mm.group(4)}{mm.group(5)}"
        sp = spatial_phrase(t, goal_region, obj)
        # 既に空間句がある/作れない場合はそのまま
        if sp and not re.search(r"\b(in front of|behind|to the left of|to the right of|next to)\b", lang):
            lang = f"{lang} {sp}"
            added += 1
        (out / p.name).write_text(_LANG.sub(f"(:language {lang})\n", t, count=1))
    print(f"{n} 件を {out} へ / 空間句を付与 {added} 件 ({added/max(n,1)*100:.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
