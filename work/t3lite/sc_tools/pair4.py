#!/usr/bin/env python3
"""対の比較を 1 本ずつ(11/24): 基準の版と比べる版を (task, ep) で突き合わせ、公式(done)と厳しい(done かつ衝突なし)の成功、得・失の回、両方成功した回の step の差を出す。
   usage: pair4.py <基準> <版,版,…> <組_k …>"""
import json, sys
P = "/Users/USER/dev/PARC2026_pre/work/t3lite/fxh/"
def ld(v, sks):
    R = {}
    for sk in sks:
        J = json.load(open(P + f"rq_{v}_{sk}.json")); J = J if isinstance(J, list) else J.get("rows", J.get("eps"))
        for j in J: R[(sk.rsplit("_", 1)[0], j["task"], int(j["ep"]))] = j
    return R
b, vs, sks = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]; B = ld(b, sks)
so = lambda j: bool(j["done"]); ss = lambda j: bool(j["done"] and not j["collided"])
for st in sorted({k[0] for k in B}): print(f"基準 {b} {st}: 公式 {sum(so(j) for k, j in B.items() if k[0] == st)} 厳しい {sum(ss(j) for k, j in B.items() if k[0] == st)} / {sum(1 for k in B if k[0] == st)}")
for v in vs:
    R = ld(v, sks); assert set(R) == set(B), (len(R), len(B))
    for st in sorted({k[0] for k in B}): print(f"{v} {st}: 公式 {sum(so(j) for k, j in R.items() if k[0] == st)} 厳しい {sum(ss(j) for k, j in R.items() if k[0] == st)}")
    g = [k for k in B if ss(R[k]) and not ss(B[k])]; l = [k for k in B if ss(B[k]) and not ss(R[k])]; bo = [k for k in B if ss(B[k]) and ss(R[k])]
    d = [R[k]["steps"] - B[k]["steps"] for k in bo]
    print(f"  厳しい成功: 得 {len(g)} 失 {len(l)} | 両方成功 {len(bo)} 本の step の差 合計 {sum(d):+d} 中央 {sorted(d)[len(d)//2]:+d}")
    for nm, L in (("得", g), ("失", l)):
        for k in sorted(L): print(f"    {nm} {k[0]} {k[1][:60]} ep{k[2]} | 基準 {'done' if B[k]['done'] else '----'}{'衝' if B[k]['collided'] else ''} {B[k]['steps']} → {'done' if R[k]['done'] else '----'}{'衝' if R[k]['collided'] else ''} {R[k]['steps']}")
