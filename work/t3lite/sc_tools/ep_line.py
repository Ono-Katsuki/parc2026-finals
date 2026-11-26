import sys, json, numpy as np
p, ep, t0, t1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); st = int(sys.argv[5]) if len(sys.argv) > 5 else 1
E = []
for l in open(p):
    if not l.startswith("{"): continue
    r = json.loads(l)
    if not E or r["t"] < E[-1][-1]["t"]: E.append([])
    E[-1].append(r)
R = E[ep]; a = R[0]; print(a["ins"], "| 見当", np.round(a["prior"], 3).tolist(), "yth", a.get("yth"))
for r in R:
    if t0 <= r["t"] <= t1 and (r["t"] - t0) % st == 0:
        print(f"t{r['t']:3d} hy {r['hy']:6.1f} e z {r['e'][2]:.3f} r0 {np.round(np.array(r['r0']) * 100, 1)} lf {r['lf']:+6.1f} hf {int(r['hf'])} held {int(r['held'])} w {r['w']:.4f} g {r['g']:+.0f} nrq {r['nrq']} ncl {r['ncl']}")
