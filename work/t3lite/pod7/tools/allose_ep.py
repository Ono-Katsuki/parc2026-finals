#!/usr/bin/env python3
"""★ 11/20 全負けを 1 本(課題 × 回)の単位で数える。usage: allose_ep.py <条件(c951|u951)> [置き場] [除く版,…]
   全重ねの対は同じ摂動なので、どの版でも落ちる本 = 部品の改良が届いていない本。その本の摂動(cond)と段を並べ、全勝の本の摂動と比べる。"""
import sys, json, glob, re, os, collections
cond = sys.argv[1]; D = sys.argv[2] if len(sys.argv) > 2 else "/root/sim/out"; SKIP = set((sys.argv[3] if len(sys.argv) > 3 else "khy,khsmoke").split(","))
def ld(n):
    R = {}
    for f in sorted(glob.glob(f"{D}/{n}_?.json")):
        J = json.load(open(f)); J = J if isinstance(J, list) else J.get("rows", J.get("episodes", J)); c = {}
        for r in J: k = c.get(r["task"], 0); c[r["task"]] = k + 1; R[(r["task"], r.get("episode", k))] = r
    return R
ok = lambda r: bool(r["done"] and not r["collided"])
V = sorted({re.sub(r"_[01]\.json$", "", os.path.basename(f))[:-len(cond) - 1] for f in glob.glob(f"{D}/*_{cond}_?.json")} - SKIP); R = {v: ld(f"{v}_{cond}") for v in V}
K = sorted(set.intersection(*[set(R[v]) for v in V])); last = "kh" if "kh" in V else V[-1]
def stage(r):
    if r["done"]: return "done衝突" if r["collided"] else "成功"
    lift = r.get("obj_lift_max") or 0; e = r.get("ee_to_obj_min"); d = r.get("obj_to_target"); d0 = r.get("obj_to_target0")
    if lift < 0.02: return "寄れず" if (e is not None and e > 0.05) else "掴めず"
    if d is not None and d0 is not None and d > 0.5 * d0: return "運べず"
    return "置けず"
n = {k: sum(ok(R[v][k]) for v in V) for k in K}
L = [k for k in K if n[k] == 0]; W = [k for k in K if n[k] == len(V)]; M = [k for k in K if 0 < n[k] < len(V)]
print(f"条件 {cond} 版 {V} 本 {len(K)}: 全負け {len(L)}・全勝 {len(W)}・割れ {len(M)}   ({last} の成功 {sum(ok(R[last][k]) for k in K)}、失敗 {sum(not ok(R[last][k]) for k in K)} のうち全負けの本 {len(L)})")
print("回ごと: " + " ".join(f"ep{e} 全負け {sum(1 for k in L if k[1] == e)}/全勝 {sum(1 for k in W if k[1] == e)}/割れ {sum(1 for k in M if k[1] == e)}" for e in sorted({k[1] for k in K})))
print("全負けの本の段(" + last + "): " + str(dict(collections.Counter(stage(R[last][k]) for k in L))))
print("全負けの本で段が版によらず同じ: " + str(sum(1 for k in L if len({stage(R[v][k]) for v in V}) == 1)) + f"/{len(L)}")
c0 = R[last][K[0]].get("cond"); print("cond の例:", json.dumps(c0, ensure_ascii=False)[:600])
print("\n== 全負けの本(" + last + " の段・持ち上げ/最接近/残り cm・cond)")
for k in L:
    r = R[last][k]; print(f"  {k[0][:62]:62s} ep{k[1]} {stage(r)}(上 {100 * (r.get('obj_lift_max') or 0):.0f} 寄 {100 * (r.get('ee_to_obj_min') or 0):.0f} 残 {100 * (r.get('obj_to_target') or 0):.0f}/{100 * (r.get('obj_to_target0') or 0):.0f}) 段の並び {'/'.join(stage(R[v][k])[:3] for v in V)} | {json.dumps(r.get('cond'), ensure_ascii=False)[:260]}")
print("\n== 全勝の本の cond")
for k in W: print(f"  {k[0][:62]:62s} ep{k[1]} | {json.dumps(R[last][k].get('cond'), ensure_ascii=False)[:260]}")
