"""dbg の記録から、回ごとに「回す網が点いたか」(ry の欄)と、素の版の記録と最初に食い違う step を出す。usage: ry_fired.py <素の dbg.jsonl> <比べる dbg.jsonl> [回,回,...]"""
import sys, json, numpy as np
def E(f):
    out = []
    for l in open(f):
        if not l.startswith("{"): continue
        r = json.loads(l)
        if not out or r["t"] < out[-1][-1]["t"]: out.append([])
        out[-1].append(r)
    return out
A, B = E(sys.argv[1]), E(sys.argv[2]); only = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
print("回の数", len(A), len(B)); fired = []
for i, (a, b) in enumerate(zip(A, B)):
    ry = [r.get("ry") for r in b if r.get("ry")]; on = bool(ry) and any(bool(v) for v in ry)
    if on: fired.append(i)
    if only is not None and i not in only: continue
    d = next((k for k, (x, y) in enumerate(zip(a, b)) if abs(x["w"] - y["w"]) > 1e-6 or np.abs(np.array(x["e"]) - np.array(y["e"])).max() > 1e-6 or x["g"] != y["g"]), None)
    print(f"  {i:2d} 回す {on} 長さ {len(a)} → {len(b)} 最初の食い違い {'なし' if d is None else 't%d: e 差 %.2gmm w %.4f/%.4f g %+.0f/%+.0f lf %.2f/%.2f nrq %d/%d' % (a[d]['t'], 1000 * np.abs(np.array(a[d]['e']) - np.array(b[d]['e'])).max(), a[d]['w'], b[d]['w'], a[d]['g'], b[d]['g'], a[d]['lf'], b[d]['lf'], a[d]['nrq'], b[d]['nrq'])}", (str(ry[0])[:90] if ry else ""))
print("回す網が点いた回", fired)
