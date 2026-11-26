# 11/14 フライパンの柄の向き: 順方向の公式 init(机の上)と、物差しの逆課題の init(コンロの上)で、柄の向き(原点 → 柄の先)とモカポットの位置を比べる(測定専用)
import os, sys, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
def hdir(sc, name="chefmate_8_frypan_1"):
    V = M.geom_verts(sc.env, name); o = np.asarray(sc.o[name + "_pos"]); d = V[:, :2] - o[:2]; far = V[np.argmax(np.linalg.norm(d, axis=1))]
    return o, far, np.degrees(np.arctan2(far[1] - o[1], far[0] - o[0])), np.linalg.norm(far[:2] - o[:2])
for bp, ip in [(_av[1], _av[2])]:
    st = torch.load(ip, weights_only=False) if ip != "-" else None
    sc = M.Scene(Path(bp), st)
    for ep in range(int(os.environ.get("NEPS", 4))):
        sc.reset(ep); o, far, ang, L = hdir(sc); mk = {k[:-4]: np.round(np.asarray(v), 3).tolist() for k, v in sc.o.items() if k.endswith("_pos") and ("moka" in k) and "_to_" not in k}
        print(f"ep{ep} 鍋 {np.round(o, 3).tolist()} 柄の先 {np.round(far[:2], 3).tolist()} 向き {ang:+.0f}° 長さ {L:.3f} 置き場 {None if sc.tgt is None else np.round(sc.tgt, 3).tolist()} {mk}", flush=True)
