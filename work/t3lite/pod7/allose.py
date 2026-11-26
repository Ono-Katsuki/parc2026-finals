#!/usr/bin/env python3
"""★ 11/20 全負けの課題を数える(ユーザーの指示)。usage: allose.py <条件(c951|u951|off951)> <素の条件(ccl|ucl|なし=-)> [置き場=/root/sim/out] [除く版,…]
   out/<版>_<条件>_{0,1}.json を全部の版で集め、課題ごとに 版 × 回 の成功を並べる。全負け = 全重ねでどの版・どの回も成功 0。
   全負けの課題は、最後の版(kh があれば kh)の 1 本ごとの段(寄れず/掴めず/運べず/置けず/done で衝突)と、素での成功数も出す。"""
import sys, json, glob, re, os, collections
cond, cl = sys.argv[1:3]; D = sys.argv[3] if len(sys.argv) > 3 else "/root/sim/out"; SKIP = set((sys.argv[4] if len(sys.argv) > 4 else "khy,khsmoke").split(","))
def ld(n):
    R = {}
    for f in sorted(glob.glob(f"{D}/{n}_?.json")):
        J = json.load(open(f)); J = J if isinstance(J, list) else J.get("rows", J.get("episodes", J)); c = {}
        for r in J: k = c.get(r["task"], 0); c[r["task"]] = k + 1; R[(r["task"], r.get("episode", k))] = r
    return R
ok = lambda r: bool(r["done"] and not r["collided"])
def names(c): return sorted({re.sub(r"_[01]\.json$", "", os.path.basename(f))[:-len(c) - 1] for f in glob.glob(f"{D}/*_{c}_?.json")} - SKIP)
V = names(cond); R = {v: ld(f"{v}_{cond}") for v in V}; C = {v: ld(f"{v}_{cl}") for v in (names(cl) if cl != "-" else [])}
T = sorted({k[0] for v in V for k in R[v]}); last = "kh" if "kh" in V else V[-1]
def stage(r):
    if r["done"]: return "done衝突" if r["collided"] else "成功"
    lift = r.get("obj_lift_max") or 0; e = r.get("ee_to_obj_min"); d = r.get("obj_to_target"); d0 = r.get("obj_to_target0")
    if lift < 0.02: return "寄れず" if (e is not None and e > 0.05) else "掴めず"
    if d is not None and d0 is not None and d > 0.5 * d0: return "運べず"
    return "置けず"
print(f"条件 {cond}  版 {V}  素 {sorted(C)}  課題 {len(T)}")
tab = []
for t in T:
    n = sum(1 for v in V for k in R[v] if k[0] == t); s = sum(ok(R[v][k]) for v in V for k in R[v] if k[0] == t)
    per = " ".join(f"{sum(ok(R[v][k]) for k in R[v] if k[0] == t)}" for v in V)
    cs = sum(ok(C[v][k]) for v in C for k in C[v] if k[0] == t); cn = sum(1 for v in C for k in C[v] if k[0] == t)
    tab.append((t, s, n, per, cs, cn))
B = collections.Counter("全負け" if s == 0 else ("全勝" if s == n else "割れ") for _, s, n, _, _, _ in tab)
ne = len([k for k in R[last]]); print(f"課題の内訳: {dict(B)}   (1 版あたり {ne} 本)")
lose = [x for x in tab if x[1] == 0]; ep = lambda t: sum(1 for k in R[last] if k[0] == t)
print(f"全負けの課題 {len(lose)} = {sum(ep(x[0]) for x in lose)} 本/版。うち素でも 0: {sum(1 for x in lose if x[4] == 0)} 課題、素では成功あり: {sum(1 for x in lose if x[4] > 0)} 課題")
print(f"{last} の失敗 {sum(not ok(r) for r in R[last].values())} 本のうち 全負けの課題の分 {sum(ep(x[0]) for x in lose)} 本、割れの課題の分 {sum(not ok(R[last][k]) for k in R[last] if k[0] not in {x[0] for x in lose})} 本")
print("\n== 全負け(全重ねでどの版も 0)。右は 素での成功/本、" + last + " の 1 本ごとの段(持ち上げ cm・手先と物の最接近 cm・物と置き先 cm)")
for t, s, n, per, cs, cn in lose:
    rs = [R[last][k] for k in sorted(R[last]) if k[0] == t]
    f = lambda r: f"{stage(r)}(上 {100 * (r.get('obj_lift_max') or 0):.0f} 寄 {100 * (r.get('ee_to_obj_min') or 0):.0f} 残 {100 * (r.get('obj_to_target') or 0):.0f}/{100 * (r.get('obj_to_target0') or 0):.0f})"
    print(f"  {t[:78]:78s} 素 {cs}/{cn} | " + " ".join(f(r) for r in rs))
print("\n== 割れ(版 " + " ".join(V) + " の成功数)・素")
for t, s, n, per, cs, cn in tab:
    if 0 < s < n: print(f"  {t[:78]:78s} {per}  素 {cs}/{cn}")
print("\n== 全勝"); print("  " + " / ".join(t[:50] for t, s, n, *_ in tab if s == n))
