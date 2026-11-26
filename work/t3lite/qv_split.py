#!/usr/bin/env python3
"""★ 11/21 測定専用: 什器の点の読み手の机上の物差し(Pod の pod7/qv8.py の出力 qv_<名>.json)を、取り置き gt_fx_a8ho の中で 什器の種類・ノイズの強さ・視点の大きさ に分けて読む。
   どこに誤差が残っているか(コンロ・レンジは 1cm 未満が要る = r3x 11/21 13:05)を、通しを回す前に見る。
   usage: qv_split.py <qv_A.json> [<qv_B.json> …] [--set gt_fx_a8ho]"""
import json, sys, re
import numpy as np
args = [a for a in sys.argv[1:] if not a.startswith("--")]; st = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "gt_fx_a8ho"
def kind(t):
    return "コンロ" if "stove" in t else "レンジ" if "microwave" in t else ("引き出し 引く" if re.search(r"_open_the_(top|bottom)_drawer", t) is None and "open" not in t.split("SCENE")[1] else "引き出し 押す")
md = lambda v: float(np.median(v)) if len(v) else float("nan")
def line(lab, R):
    if not R: return
    a = np.array([r["a"] for r in R]); g = np.array([r["ang"] for r in R if r.get("ang") is not None])
    print(f"  {lab:24s} n {len(R):3d} A 中央 {md(a):5.2f}cm 1cm 以内 {np.mean(a <= 1):.2f} 2cm 以内 {np.mean(a <= 2):.2f} 6cm 超 {np.mean(a > 6):.2f} | 向き 中央 {md(g):4.1f}° 15° 超 {np.mean(g > 15) if len(g) else float('nan'):.2f}")
for p in args:
    D = [r for r in json.load(open(p)) if r["d"] == st and r.get("a") is not None]; print(f"\n== {p.split('/')[-1]} {st} {len(D)} 枚")
    line("全部", D)
    for k in sorted({kind(r["task"]) for r in D}): line(k, [r for r in D if kind(r["task"]) == k])
    nz = sorted({r["noise"] for r in D}); cut = [np.percentile([r["noise"] for r in D], q) for q in (33, 66)]
    line(f"ノイズ 〜{cut[0]:.0f}", [r for r in D if r["noise"] <= cut[0]]); line(f"ノイズ 〜{cut[1]:.0f}", [r for r in D if cut[0] < r["noise"] <= cut[1]]); line(f"ノイズ {cut[1]:.0f} 超", [r for r in D if r["noise"] > cut[1]])
    va = lambda r: max(abs(r["view"][0]), abs(r["view"][3]), abs(r["view"][4])) if len(r["view"]) >= 5 else 0
    for lo, hi in ((0, 8), (8, 16), (16, 999)): line(f"視点の回り {lo}〜{hi}°", [r for r in D if lo <= va(r) < hi])
    for t in sorted({r["task"] for r in D}): line(t[2:26] + "…" + t[-14:], [r for r in D if r["task"] == t])
print("QVSPLIT_DONE")
