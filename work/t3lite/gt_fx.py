"""★ 11/14 Qwen の位置当ての学習例を什器だけの逆転(引き出し・コンロ・レンジ)で作る。形式は gt_off.py と同じ(vlm_ft5.py がそのまま読む)。
   "object" = 触る所の名前(fx4.NAME: 型を決める)、"pick" = A(触れ始めの手先の位置)、"place" = B(動かす先)。初期状態は順方向の終わりの状態 + 種(学習 10〜、物差しは 0〜3)。
   usage: python gt_fx.py --out work/t3lite/gt_fx [--lo 10] [--n 60]   (SHARD=k/n)"""
import sys, json, os, re
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import fx4 as F; sys.argv = _av
import numpy as np
from pathlib import Path
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
M = F.M; A_ = sys.argv; arg = lambda k, d: A_[A_.index(k) + 1] if k in A_ else d
OUT = Path(arg("--out", "work/t3lite/gt_fx")); OUT.mkdir(parents=True, exist_ok=True); LO = int(arg("--lo", 10)); N = int(arg("--n", 60)); tot = 0
stems = [x for x in sorted(F.BENCH) if arg("--only", "") in x]
if os.environ.get("SHARD"): k, n = map(int, os.environ["SHARD"].split("/")); stems = stems[k::n]
for stem in stems:
    sc = M.Scene(F.BD / (stem + ".bddl")); sc.ends = M.TX().end_states(F.BENCH[stem]["source"]); lang = re.search(r"\(:language\s+(.*?)\)", sc.text, re.S).group(1).strip(); made = 0; out = 0
    for ep in range(LO, LO + N):
        sc.reset(ep); mode, A, B, yt = F.points(sc)
        if not mode: break
        nm = F.name_of(sc, A); o = sc.o; im = np.asarray(o["agentview_image"]); h, w = im.shape[:2]
        Mx = get_camera_transform_matrix(sc.env.sim, "agentview", h, w); pts = {"obj": np.asarray(A, np.float64), "tgt": np.asarray(B, np.float64), "eef": np.asarray(o["robot0_eef_pos"], np.float64)}
        pix = {k: project_points_from_world_to_camera(v[None], Mx, h, w)[0].tolist() for k, v in pts.items()}
        out += not all(0 <= pix[k][i] < (h, w)[i] for k in ("obj", "tgt") for i in (0, 1))
        np.savez_compressed(OUT / f"{stem[:120]}_ep{ep}.npz", image=im, wrist=np.asarray(o["robot0_eye_in_hand_image"]),
                            meta=json.dumps({"task": stem, "ep": ep, "instruction": lang, "obj_name": nm.replace(" ", "_"), "region": "", "mode": mode, "yaw": yt, "pix_rowcol": pix, "world": {k: v.tolist() for k, v in pts.items()}}))
        made += 1
    tot += made; print(f"{stem[2:60]} {made} 枚 「{lang}」 名前 {nm if made else None} 画面の外 {out} 例 A {np.round(A, 3).tolist() if made else None} 画面 {[[round(x) for x in pix[k]] for k in ('obj', 'tgt')] if made else None}", flush=True); sc.env.close()
print("GT_FX_DONE", tot, flush=True)
