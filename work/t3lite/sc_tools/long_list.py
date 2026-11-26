import numpy as np, json, glob, sys
rows = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); T = z["traj"]
        if not (m["done"] and not m["collided"]): continue
        p, a = T[:, :3], T[:, 14:21]; v = np.linalg.norm(np.diff(p, axis=0), axis=1) * 100
        g = a[:, 6] > 0; sw = int((np.diff(g.astype(int)) != 0).sum())
        still = v < 0.3; cl = g[1:]
        rows.append((len(T), f.split("/")[-1][:70], sw, int((still & cl).sum()), int((still & ~cl).sum())))
for r in sorted(rows, reverse=True)[:8]: print(f"{r[0]:4d} step  指の切替 {r[2]:2d}  止まり(閉) {r[3]:3d}  止まり(開) {r[4]:3d}  {r[1]}")
