#!/usr/bin/env python3
"""done の回の着地の形を再生の記録 rp_<版>_<組_k>.jsonl から分ける(11/23・sim は回さない)。
   離した step = 物が 3cm 上がった後に初めて指が開いた(gw > .03)step。そのときの物の高さ − 終わりの高さ = 落とした高さ。
   「押しつけ」= 離す前に物が終わりの高さ +5mm 以内まで降りていた(指を閉じたまま接触)。動いた物(関心物も脇も)の最大の動きも並べる。
   usage: land_mode.py <版> <組_k …> [-v]"""
import json, sys, re
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; ver = a[0]; rows = []
for sk in a[1:]:
    for l in open(P + f"rp_{ver}_{sk}.jsonl"):
        r = json.loads(l)
        if not r["done"]: continue
        gw = np.array(r["gw"]); op = np.array(r["op"]); z = op[:, 2]; lift = z - z[0]; up = np.where(lift > .03)[0]
        if len(up) == 0: rows.append((sk, r["task"], r["ep"], r["steps"], "上がらず", 0, 0, 0, {})); continue
        rel = [t for t in range(up[0], len(gw)) if gw[t] > .03]; zf = float(z[-1]); t1 = rel[0] if rel else len(gw) - 1
        # 指が開き始める step(gw が増え始める)を離しとみる: 開き切り(.03)より数 step 早い
        t0 = t1
        while t0 > up[0] and gw[t0 - 1] < gw[t0] - 1e-4: t0 -= 1
        drop = float(z[t0] - zf); vz = float(z[t0] - z[max(t0 - 3, 0)]) / 3 if t0 >= 3 else 0.0
        mv = {}; 
        for src in ("ser", "oser"):
            for n, v in (r.get(src) or {}).items():
                v = np.array(v) * 1000
                if n != r.get("obj") and v.max() > 1.0: mv[n + ("(関)" if src == "oser" else "(脇)")] = (round(float(v.max()), 1), int(np.argmax(v > 1.0)))
        rows.append((sk, r["task"], r["ep"], r["steps"], "押しつけ" if drop < .005 else "空中で離す", drop * 100, vz * 100, t0, {k: v for k, v in mv.items() if v[1] >= up[0]}))
D = [r for r in rows if r[4] != "上がらず"]
for k in ("押しつけ", "空中で離す"):
    d = [r for r in D if r[4] == k]
    if d: print(f"{k}: {len(d)} 本 | 落とした高さ 中央 {np.median([r[5] for r in d]):.1f}cm(10〜90% {np.percentile([r[5] for r in d], 10):.1f}〜{np.percentile([r[5] for r in d], 90):.1f})| 離す直前の物の降りる速さ 中央 {np.median([r[6] for r in d]):+.2f}cm/step | 上げた後に物以外が 1mm 超動いた {sum(1 for r in d if r[8])} 本")
if V:
    for r in sorted(rows, key=lambda r: (r[4], r[0], r[1])): print("  ", r[4], r[0], r[1][:58], f"ep{r[2]} {r[3]}step 落とし {r[5]:4.1f}cm 速さ {r[6]:+.2f} t離し {r[7]}", r[8] or "")
