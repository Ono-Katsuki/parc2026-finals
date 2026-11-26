import numpy as np, json, glob, sys, os
A, B = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(A + "/*.npz")):
    g = os.path.join(B, os.path.basename(f))
    for nm, p in (("候補", f), ("基準Mac", g)):
        if not os.path.exists(p): print("  無い", p[-60:]); continue
        z = np.load(p, allow_pickle=False); m = json.loads(str(z["meta"])); T = z["traj"]; pos, act = T[:, :3], T[:, 14:21]; gr = act[:, 6]
        sw = [i for i in range(1, len(T)) if gr[i] != gr[i - 1]]; c = next((i for i in sw if gr[i] > 0), None)
        s = f"{os.path.basename(p)[:52]:52s} {nm:6s} done {int(m['done'])} n {len(T):3d} 指の切替 {len(sw):2d} 最低 z {pos[:, 2].min():.3f}"
        if c is not None: s += f" 初めて閉じた step {c:3d} そのとき xyz {pos[c, 0]:.3f} {pos[c, 1]:.3f} {pos[c, 2]:.3f} yaw指令の和 {act[:c, 5].sum():+.2f}"
        print(s)
