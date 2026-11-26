import numpy as np, json, glob, sys, os
# usage: tj1.py <課題の部分文字列> <ep> <名_条件> [<名_条件> ...]  1 本の軌跡を版ごとに並べる(手先の z・指・停滞)
pat, ep = sys.argv[1], sys.argv[2]
for nm in sys.argv[3:]:
    fs = [f for f in glob.glob(f"/root/sim/out/{nm}_?_tj/*_ep{ep}.npz") if pat in os.path.basename(f)]
    for f in sorted(fs):
        z = np.load(f, allow_pickle=False); m = json.loads(str(z["meta"])); T = z["traj"]; pos, act = T[:, :3], T[:, 14:21]; gr = act[:, 6]
        sw = [i for i in range(1, len(T)) if gr[i] != gr[i - 1]]
        print(f"{nm:10s} {os.path.basename(f)[:50]:50s} done {int(m['done'])} 衝突 {int(m['collided'])} n {len(T)} 指の切替 {sw[:8]} 最低 z {pos[:, 2].min():.3f}")
        for i in sw[:4]:
            print(f"     step {i:3d} 指 {gr[i-1]:+.0f}→{gr[i]:+.0f} 手先 xyz {pos[i,0]:.3f} {pos[i,1]:.3f} {pos[i,2]:.3f}  その後 15 step の z {pos[min(i+15,len(T)-1),2]:.3f}  30 step {pos[min(i+30,len(T)-1),2]:.3f}")
        k = min(len(T) - 1, 299); print(f"     最後 xyz {pos[k,0]:.3f} {pos[k,1]:.3f} {pos[k,2]:.3f}  z の列(10 step ごと) " + " ".join(f"{v:.2f}" for v in pos[::10, 2][:30]))
