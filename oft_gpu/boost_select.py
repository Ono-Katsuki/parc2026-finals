#!/usr/bin/env python3
"""★ 11/02 配合(make_mix の GROUPS.json + <group>/SELECT.json)の中で、まだ学習に見せていない手本だけ多重度を K 倍にする。
記録 records/2026-10-30/r3x.md「ポテンシャルを取るには配合を直す」(ユーザーの指示)。
  均等の配合(T2 5,713 本)だと、新しい手本(穴の手本 175・DAgger の直し 57)は残りの step で 1 本あたり 0.2 回しか見られない。
  T1 は 1 本あたり約 0.8 回分で覚えた → K=8 で新しい手本は 1 本あたり約 1.3 回分(学習の約 25%)、既に覚えた分は残りの 75% で見続ける。
新しい手本 = 実体の置き場(リンクの先のフォルダ名)が --src-re に当たるもの。既定は 11/01〜02 に作った置き場:
  ppds20〜46(T1 の DAgger の平滑化 20〜25・32〜34、T2 の DAgger 26〜31、ラメキン 35〜37、椀 38〜40、皿 41〜46)・ramekin_i0・t2hole_bowl_i0・
  t2plate_i0・t2plate2_i0・dagt1_fill_*・dagt2_fill_*。
学習器(work/dpo_data_loader.load_training_episodes)は SELECT.json の多重度ぶん同じエピソードを並べる。二重掛けを防ぐため BOOST.json を置く。
usage: python boost_select.py <配合 例 /work/mix_r3_r3t2m3> <K> [--src-re 正規表現] [--dry]
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

DEFAULT_RE = r"^(ppds(2[0-9]|3[0-9]|4[0-6])_i0|ramekin_i0|t2hole_bowl_i0|t2plate2?_i0|dagt[12]_fill_.+)$"
ap = argparse.ArgumentParser()
ap.add_argument("mix"); ap.add_argument("k", type=int)
ap.add_argument("--src-re", default=DEFAULT_RE)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
mix = Path(a.mix)
if a.k < 1:
    sys.exit("★ K は 1 以上")
groups = json.loads((mix / "GROUPS.json").read_text())
mark = mix / "BOOST.json"
if mark.exists():
    sys.exit(f"★ 既に倍率を掛けた配合({mark})→ 二重には掛けない")
rx = re.compile(a.src_re)


def source_of(gd: Path, name: str) -> str:
    """リンクの先の実体のフォルダ名(r3gen/<作り手>/<ファイル>)。読めなければ名前の 2 番目(選び出し名__作り手__元の名前)"""
    p = gd / name
    try:
        real = Path(os.path.realpath(p))
        if real.exists() and real != p:
            # ★ 11/02 夜 data-push は symlink の先を実体で S3 に上げる → 次の箱で data-pull した選び出し(dgte_*)はリンクでなく実体のコピー。
            #   選び出しのファイル名は <作り手>__<元の名前>(r3_select_demos.py)なので、実体が選び出しの置き場にあれば名前の先頭を作り手とする
            if real.parent.name.startswith("dgte_"):
                return real.name.split("__")[0]
            return real.parent.name
    except OSError:
        pass
    parts = name.split("__")
    return parts[1] if len(parts) >= 3 else parts[0]


tot0 = tot1 = b0 = 0
per_src = Counter(); files = Counter()
new_sel = {}
for g in groups:
    sp = mix / g / "SELECT.json"
    if not sp.is_file():
        continue
    sel = json.loads(sp.read_text())
    for name, eps in sel.items():
        src = source_of(mix / g, name)
        hit = bool(rx.match(src))
        for idx in list(eps):
            m = int(eps[idx]); tot0 += m
            if hit:
                b0 += m; eps[idx] = m * a.k; per_src[src] += m
            tot1 += int(eps[idx])
        if hit:
            files[src] += 1
    new_sel[g] = sel
if not b0:
    sys.exit(f"★ 新しい手本が 1 本も当たらない(--src-re {a.src_re})→ 何も書かない")
print(f"新しい手本 {sum(files.values())} ファイル・{b0} エピソード / 全 {tot0}(学習に占める割合 {b0 / tot0:.1%} → ×{a.k} で {b0 * a.k / tot1:.1%})")
print("  作り手別:", dict(per_src.most_common()))
if a.dry:
    print("(--dry: 書き換えない)")
    sys.exit(0)
for g, sel in new_sel.items():
    sp = mix / g / "SELECT.json"
    tmp = sp.with_name("SELECT.json.boost_tmp")
    tmp.write_text(json.dumps(sel, indent=0, sort_keys=True))
    os.replace(tmp, sp)
mark.write_text(json.dumps({"k": a.k, "src_re": a.src_re, "boosted_episodes": b0, "total_before": tot0, "total_after": tot1,
                            "share_before": b0 / tot0, "share_after": b0 * a.k / tot1, "per_src": dict(per_src)}, ensure_ascii=False, indent=1))
print(f"→ {mix} の SELECT.json を書き換えた(BOOST.json)")
