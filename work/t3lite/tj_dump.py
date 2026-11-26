"""軌跡 1 本を step ごとに出す(手先 xyz cm・指令 7 つ)。usage: tj_dump.py <npz> <from> <to> [every]"""
import numpy as np, json, sys
z = np.load(sys.argv[1]); m = json.loads(str(z["meta"])); T = z["traj"]; a, b = int(sys.argv[2]), int(sys.argv[3]); e = int(sys.argv[4]) if len(sys.argv) > 4 else 1
print({k: m[k] for k in ("task", "ep", "done", "collided", "steps") if k in m}, "列:", T.shape)
for t in range(a, min(b, len(T)), e):
    p = T[t, :3] * 100; act = T[t, 14:21]
    print(f"{t:4d}  xyz {p[0]:6.1f} {p[1]:6.1f} {p[2]:6.1f}   指令 " + " ".join(f"{v:+.2f}" for v in act))
