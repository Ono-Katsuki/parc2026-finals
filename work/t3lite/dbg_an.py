import json, sys, numpy as np
S = sys.argv[1]
tr = [json.loads(l) for l in open(S + "/mug_trace.jsonl")]; se = [json.loads(l) for l in open(S + "/mug_sense.jsonl")]
def split(rows):
    eps = []
    for r in rows:
        if r["t"] == 0: eps.append([])
        eps[-1].append(r)
    return eps
T, E = split(tr), split(se)
res = {(r["task"], r["ep"]): r for r in json.load(open(S + "/mug_e2e.json"))} if len(sys.argv) > 2 else {}
for a, b in zip(T, E):
    off = len(a) - len(b); k = (a[0]["task"], a[0]["ep"]); r = res.get(k, {})
    print(f"\n== {k[0][2:60]} ep{k[1]} 物 {a[0]['obj_name']} done {r.get('done')} 衝突 {r.get('collided')} 持ち上げ {r.get('obj_lift_max')} step {len(a)} Qwen 待ち {off}")
    o0 = np.array(a[0]["obj"]); pr = np.array(b[0]["prior"]); print(f"   Qwen 掴む点 − 物: 水平 {np.linalg.norm((pr[:3]-o0)[:2])*100:.1f}cm z {100*(pr[2]-o0[2]):+.1f}  bow {b[0]['bow']}")
    for i in list(range(0, len(b), 15)):
        x, y = a[i + off], b[i]; o = np.array(x["obj"]); oh = np.array(y["oh"]); e = np.array(y["e"])
        print(f"   t{x['t']:3d} 感じた物 − 物: 水平 {np.linalg.norm((oh-o)[:2])*100:4.1f} (dx {100*(oh-o)[0]:+.1f} dy {100*(oh-o)[1]:+.1f}) z {100*(oh-o)[2]:+5.1f} | 手 − 物: 水平 {np.linalg.norm((e-o)[:2])*100:4.1f} (dy {100*(e-o)[1]:+.1f}) z {100*(e-o)[2]:+5.1f} | lf {y['lf']:+.1f} 指 {y['w']:.4f} 物の上がり {100*(o[2]-o0[2]):+.1f}")
