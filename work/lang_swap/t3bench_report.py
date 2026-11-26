"""10/03 T3 ベンチ(work/t3_bench 34 タスク × 1 本)の比較。分類は 09/09 の run_f5rep_bench.sh と同じ。"""
import collections, glob, json, statistics as st
from pathlib import Path
OUT = Path("work/logs/t3b_1003")
def cls(r):
    if r.get('done') and r.get('collided'): return "衝突で失格"
    if r.get('done'): return "成功"
    if r.get('ee_to_obj_min', 9) > 0.10: return "近づけない"
    if r.get('obj_lift_max', 0) <= 0.02: return "触れたが掴めない"
    t, t0 = r.get('obj_to_target', -1), r.get('obj_to_target0', -1)
    if t < 0 or t0 <= 0: return "掴んだが不明"
    return "掴んだが運べない" if t >= t0 * 0.8 else "運んだが置けない"
runs = {}
for name in ["r1", "r2lang", "r2laux", "r2lcon"]:
    rs = []
    for f in sorted(glob.glob(str(OUT / f"chunks_{name}/c*.json"))):
        rs += json.load(open(f))
    if rs: runs[name] = rs
for name, rs in runs.items():
    c = collections.Counter(cls(r) for r in rs)
    ee = [r.get('ee_to_obj_min', 9) for r in rs]
    lift = sum(1 for r in rs if r.get('obj_lift_max', 0) > 0.02)
    ok = sum(1 for r in rs if r.get('done') and not r.get('collided'))
    print(f"{name:7s} n={len(rs):2d} 成功 {ok}  掴み(>2cm) {lift}  手先と物の最短 中央 {st.median(ee):.3f}m  " + " ".join(f"{k}:{v}" for k, v in c.most_common()))
if "r1" in runs:
    base = {r['task']: r for r in runs["r1"]}
    for name, rs in runs.items():
        if name == "r1": continue
        m = {r['task']: r for r in rs}; com = [t for t in base if t in m]
        closer = sum(1 for t in com if m[t].get('ee_to_obj_min', 9) < base[t].get('ee_to_obj_min', 9) - 0.01)
        farther = sum(1 for t in com if m[t].get('ee_to_obj_min', 9) > base[t].get('ee_to_obj_min', 9) + 0.01)
        gl = sum(1 for t in com if m[t].get('obj_lift_max', 0) > 0.02 and base[t].get('obj_lift_max', 0) <= 0.02)
        ll = sum(1 for t in com if m[t].get('obj_lift_max', 0) <= 0.02 and base[t].get('obj_lift_max', 0) > 0.02)
        print(f"  R1 と対応({len(com)} タスク) {name}: 近づけた {closer} / 遠のいた {farther}、新たに掴んだ {gl} / 掴めなくなった {ll}")
