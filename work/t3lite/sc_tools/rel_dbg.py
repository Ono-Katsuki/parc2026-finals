#!/usr/bin/env python3
"""離す瞬間の高さと速さを、サーバの記録(dbg)だけから読む(11/23・sim も再生も要らない。通しが終わった組からすぐ読める)。
   物の本当の高さの見当 = ZL +(手の高さ − 掴んだときの手の高さ)。離す = 上げた(手が掴んだ高さから 3cm 超)あと、初めて指の指令が開く(g < 0)step。
   出す数: 離すときの「物 − 置き場の見当」の高さ[cm]・その直前 3 step の手の降りる速さ[cm/step]・ZL − 置き場[cm]・掛け金 zpl が立っていた step 数。
   usage: rel_dbg.py <版> <組_k …> [-v] [--cmp <比べる版>]"""
import json, sys
import numpy as np
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"; a = [x for x in sys.argv[1:] if not x.startswith("-")]; V = "-v" in sys.argv; C = None
if "--cmp" in sys.argv: C = sys.argv[sys.argv.index("--cmp") + 1]; a = [x for x in a if x != C]
def load(ver, sk):
    J = json.load(open(P + f"rq_{ver}_{sk}.json")); J = J if isinstance(J, list) else J.get("rows", J.get("eps")); eps = []; cur = []; pt = 10 ** 9
    for l in open(P + f"rq_{ver}_{sk}.dbg.jsonl"):
        r = json.loads(l)
        if r["t"] < pt and cur: eps.append(cur); cur = []
        cur.append(r); pt = r["t"]
    if cur: eps.append(cur)
    out = {}
    for i, E in enumerate(eps):
        j = J[i] if i < len(J) else {}
        pre = None; zg = None; rel = None; up = False
        for k, d in enumerate(E):
            if not d["held"] and d["w"] > .03: pre = d; zg = None; up = False
            elif d["held"] and pre is not None:
                if zg is None: zg = d["e"][2]
                if d["e"][2] - zg > .03: up = True
                if up and d["g"] < 0: rel = k; break
        if pre is None or zg is None: out[i] = dict(j=j, rel=None, end=None); continue
        if rel is None:   # 離さないまま終わった(閉じたまま当たって done か、300 まで)→ 最後の step の高さと速さ
            d = E[-1]; zl = pre["e"][2] + pre["r0"][2]; tz = float(np.median([x["e"][2] + x["r1"][2] for x in E[-15:]]))
            out[i] = dict(j=j, rel=None, end=((zl + d["e"][2] - zg - tz) * 100, (d["e"][2] - E[max(0, len(E) - 4)]["e"][2]) / 3 * 100, (zl - tz) * 100), nz=sum(1 for x in E if x.get("zpl"))); continue
        d = E[rel]; zl = pre["e"][2] + pre["r0"][2]; tz = float(np.median([x["e"][2] + x["r1"][2] for x in E[max(0, rel - 15):rel + 1]]))
        oz = zl + d["e"][2] - zg; sp = (d["e"][2] - E[max(0, rel - 3)]["e"][2]) / max(1, min(3, rel)) * 100
        out[i] = dict(j=j, rel=d["t"], h=(oz - tz) * 100, sp=sp, dz=(zl - tz) * 100, nz=sum(1 for x in E if x.get("zpl")), n=len(E))
    return out
ver = a[0]
for sk in a[1:]:
    A = load(ver, sk); B = load(C, sk) if C else None
    for nm, X in ((ver, A),) + (((C, B),) if C else ()):
        R = [x for x in X.values() if x["rel"] is not None]; hi = [x for x in R if x["dz"] > 4.5]; lo = [x for x in R if x["dz"] <= 4.5]
        f = lambda L, k: (f"{np.median([x[k] for x in L]):+.1f}" if L else "—")
        print(f"{nm} {sk}: {len(X)} 本・離した {len(R)} | 段差 > 4.5cm {len(hi)} 本: 離す高さ 中央 {f(hi, 'h')}cm・速さ {f(hi, 'sp')}cm/step | 段差 ≤ 4.5cm {len(lo)} 本: 離す高さ 中央 {f(lo, 'h')}cm・速さ {f(lo, 'sp')}cm/step")
    if V:
        for i, x in A.items():
            j = x["j"]; s = f"  {str(j.get('task'))[:50]:50s} ep{j.get('ep')} " + ("done" if j.get("done") else "----") + ("衝" if j.get("collided") else "  ") + f" {j.get('steps')}"
            g = lambda x: (("離さず" + ("" if x.get("end") is None else f" 段差 {x['end'][2]:+.1f} 最後の高さ {x['end'][0]:+.1f}cm 速さ {x['end'][1]:+.2f} 掛け金 {x.get('nz', 0)}")) if x["rel"] is None else f"t={x['rel']} 段差 {x['dz']:+.1f} 離す高さ {x['h']:+.1f}cm 速さ {x['sp']:+.2f} 掛け金 {x['nz']}")
            s += " | " + g(x)
            if B and i in B: y = B[i]; jj = y["j"]; s += "  ‖ " + ("done" if jj.get("done") else "----") + ("衝" if jj.get("collided") else "  ") + f" {jj.get('steps')} " + g(y)
            print(s)
