"""★ 11/13 Qwen の位置当ての学習例を、任意の bddl 置き場 × init 置き場で作る(gt_off.py と同じ形式。vlm_ft5.py がそのまま読む)。
   根拠: 仕切り箱の本(物差し init_c)は Qwen の掴む点が 5cm 超 30/80 本で、そこは成功 5/27(5cm 以内は 36/50)。学習用 init(work/t3_gtr_init_c2、物差しと別)の例が Qwen の学習に入っていなかった。
   usage: python gt_any.py --list L.txt --bddl DIR --init DIR --out work/t3lite/gt_cad [--lo 0] [--n 40]"""
import sys, json, re
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from pathlib import Path
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
A = sys.argv; arg = lambda k, d=None: A[A.index(k) + 1] if k in A else d
OUT = Path(arg("--out")); OUT.mkdir(parents=True, exist_ok=True); LO = int(arg("--lo", 0)); N = int(arg("--n", 40)); BD = Path(arg("--bddl")); ID = Path(arg("--init")); tot = 0
for n in [l.strip() for l in open(arg("--list")) if l.strip()]:
    ev = torch.load(ID / f"{n}.pruned_init", weights_only=False)
    sc = M.Scene(BD / f"{n}.bddl", ev); lang = re.search(r"\(:language\s+(.*?)\)", sc.text, re.S).group(1).strip(); made = 0
    for ep in range(LO, min(LO + N, len(ev))):
        sc.reset(ep); o = sc.o; im = np.asarray(o["agentview_image"]); h, w = im.shape[:2]
        if not (0.5 < float(sc.o0[2]) < 1.6): continue   # 飛んだ物(高さが卓の外)は例にしない
        Mx = get_camera_transform_matrix(sc.env.sim, "agentview", h, w); pts = {"obj": np.asarray(sc.o0, np.float64), "eef": np.asarray(o["robot0_eef_pos"], np.float64)}
        if sc.tgt is not None: pts["tgt"] = np.asarray(sc.tgt, np.float64)
        pix = {k: project_points_from_world_to_camera(v[None], Mx, h, w)[0].tolist() for k, v in pts.items()}
        np.savez_compressed(OUT / f"{n[:120]}_ep{ep}.npz", image=im, wrist=np.asarray(o["robot0_eye_in_hand_image"]),
                            meta=json.dumps({"task": n, "ep": ep, "instruction": lang, "obj_name": sc.obj, "region": sc.region, "pix_rowcol": pix, "world": {k: v.tolist() for k, v in pts.items()}}))
        made += 1
    tot += made; print(f"{n[:70]} {made} 枚(init {len(ev)} 本) 物 {sc.obj} 置き場 {sc.region}", flush=True); sc.env.close()
print("GT_ANY_DONE", tot, flush=True)
