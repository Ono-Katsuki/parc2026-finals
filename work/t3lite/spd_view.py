"""★ 11/21 測定専用(軽い計算だけ): 手先の速さの形を 1 step 1 文字で並べて見る(0〜9 = 0.15cm/step 刻み、. = 0.1cm/step 未満)。下の行は指の指令(c = 閉じる・o = 開く)。
   T3 の軌跡(PARC_T3_TRAJ の npz: traj)と π の結果(collect_dpo の npz: state_0 / action_0)の両方を読む。採点と同じ式の SPARC を添える。
   usage: spd_view.py <npz の置き場> <本数> [課題名の一部]"""
import sys, glob, json, numpy as np
sys.path.insert(0, ".")
from pipeline.total_score import compute_sparc
D, N = sys.argv[1], int(sys.argv[2]); pat = sys.argv[3] if len(sys.argv) > 3 else ""
n = 0
for f in sorted(glob.glob(D + "/*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
    if "traj" in z.files:
        T = z["traj"]; p, g = T[:, :3], T[:, 20]; ok = m["done"] and not m["collided"]; name = f"{m['task'][:60]} ep{m['ep']}"
    else:
        e = m["episodes"][0]; p, g = z["state_0"][:, :3], z["action_0"][:, 6]; ok = bool(e["success"]); name = m["task_id"][:60]
    if not ok or pat not in name: continue
    sp = np.linalg.norm(np.diff(p, axis=0), axis=1) * 100
    s = "".join("." if v < 0.1 else str(min(9, int(v / 0.15))) for v in sp)
    gg = "".join("c" if v > 0 else "o" for v in g[:len(sp)])
    print(f"{name}  step {len(p)}  SPARC {compute_sparc(p, 0.05):.2f}  止 {int((sp < 0.1).sum())}  遅 {int((sp < 0.3).sum())}  高さ {p[:, 2].min():.3f}〜{p[:, 2].max():.3f}")
    for i in range(0, len(s), 150): print("  " + s[i:i + 150]); print("  " + gg[i:i + 150])
    n += 1
    if n >= N: break
