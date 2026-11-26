#!/usr/bin/env python3
"""★ 11/12 本の向きのモデル用: 課題 × init の t=0 の正面の絵・物の位置・物の yaw・手先の目標 yaw を保存(sim は reset だけ、DINO なし)。
   usage: yaw_collect.py --bddl DIR --init-dir DIR --eps 0-39 --out F.npz [--pat book]"""
import argparse, io, os, pathlib, sys
import numpy as np, torch
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--bddl"); ap.add_argument("--init-dir"); ap.add_argument("--eps", default="0-39"); ap.add_argument("--out"); ap.add_argument("--pat", default="book"); ap.add_argument("--gen", type=int, default=0); ap.add_argument("--ep0", type=int, default=2000); a = ap.parse_args()   # --gen N: 11/13 init の置き場なしで、順方向の終わり + ずらし(ENDS_ALL=1 JYAW=3.1416)から 1 課題 N 枚作る(--bddl の中の --pat を含む課題)
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
def jpg(x):
    b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(x)).save(b, "JPEG", quality=95); return np.frombuffer(b.getvalue(), np.uint8)
lo, hi = map(int, a.eps.split("-")); Fm, P, Y, T, N, E = [], [], [], [], [], []
for ip in ([] if a.gen else sorted(pathlib.Path(a.init_dir).glob("*.pruned_init"))):
    t = ip.name[:-len(".pruned_init")]; bp = pathlib.Path(a.bddl) / (t + ".bddl")
    if a.pat not in t or not bp.exists(): continue
    init = torch.load(ip, weights_only=False)
    try: sc = M.Scene(bp, init)
    except Exception as e: print("x", t[:60], str(e)[:80], flush=True); continue
    n = 0
    for ep in range(lo, min(hi + 1, len(init))):
        try: sc.reset(ep)
        except Exception as e: print("x reset", t[:50], ep, str(e)[:60], flush=True); continue
        q = sc.o.get(f"{sc.obj}_quat"); oy = M.yaw_of(q); pl = M.yaw_plan(sc.obj, oy)
        Fm.append(jpg(sc.o["agentview_image"])); P.append(np.asarray(sc.o[f"{sc.obj}_pos"], np.float32)); Y.append(oy); T.append(pl[1] if pl else 0.0); N.append(t); E.append(ep); n += 1
    print(t[:70], n, flush=True)
if a.gen:
    for bp in sorted(pathlib.Path(a.bddl).glob("*.bddl")):
        t = bp.stem
        if a.pat not in t: continue
        try: sc = M.Scene(bp, None)
        except Exception as e: print("x", t[:60], str(e)[:80], flush=True); continue
        if os.environ.get("NOENDS") and sc.ends: continue
        n = 0
        for ep in range(a.ep0, a.ep0 + 4 * a.gen):
            if n >= a.gen: break
            try: sc.reset(ep)
            except Exception as e: print("x reset", t[:50], ep, str(e)[:60], flush=True); continue
            if not sc.ends:   # 順方向の終わりの状態が無い課題は bddl の配置で yaw が固定 → ここで全部の物を回して静止させる
                import random; M.TX().jitter_state(sc.env, random.Random(ep), 0.0, float(os.environ.get("JYAW", 0.35))); dim = sc.env.robots[0].action_dim
                for _ in range(10): o_, _, _, _ = sc.env.step(np.zeros(dim))
                sc.o = o_
            q = sc.o.get(f"{sc.obj}_quat"); oy = M.yaw_of(q); pl = M.yaw_plan(sc.obj, oy)
            if abs(float(np.asarray(sc.o[f"{sc.obj}_pos"])[2]) - float(sc.o0[2])) > 0.02: continue
            Fm.append(jpg(sc.o["agentview_image"])); P.append(np.asarray(sc.o[f"{sc.obj}_pos"], np.float32)); Y.append(oy); T.append(pl[1] if pl else 0.0); N.append(t); E.append(ep); n += 1
        print(t[:70], n, flush=True)
np.savez(a.out, F=np.array(Fm, dtype=object), P=np.stack(P), Y=np.array(Y, np.float32), T=np.array(T, np.float32), N=np.array(N), E=np.array(E)); print("YAW_COLLECT_DONE", len(Y), flush=True)
