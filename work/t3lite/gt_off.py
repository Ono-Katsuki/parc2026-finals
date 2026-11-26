"""★ 11/12 Qwen の位置当ての学習例を公式の配布 4 課題 × 公式 init で作る(課題は学習から抜かず初期状態で分ける: 学習 10〜49、物差し o は 0〜9)。
   根拠: 公式の本は置き場所の答えが 25.5cm ずれ(机の上の目印の無い領域)、掴む点も中央 4.4cm・高さ +3.1cm。形式は gt_cover.py と同じ(vlm_ft5.py がそのまま読む)。
   usage: python gt_off.py --out work/t3lite/gt_off [--lo 10] [--n 40]"""
import sys, json, re
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from pathlib import Path
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
A = sys.argv; arg = lambda k, d: A[A.index(k) + 1] if k in A else d
OUT = Path(arg("--out", "work/t3lite/gt_off")); OUT.mkdir(parents=True, exist_ok=True); LO = int(arg("--lo", 10)); N = int(arg("--n", 40))
F = Path.home() / "dev/PARC2026_final/compe/t3/assets"; tot = 0
for bp in sorted((F / "bddl_files/libero_t3").glob("*.bddl")):
    n = bp.stem; ev = torch.load(F / "init_files/libero_t3" / f"{n}.pruned_init", weights_only=False)
    sc = M.Scene(bp, ev); lang = re.search(r"\(:language\s+(.*?)\)", sc.text, re.S).group(1).strip(); made = 0
    for ep in range(LO, min(LO + N, len(ev))):
        sc.reset(ep); o = sc.o; im = np.asarray(o["agentview_image"]); h, w = im.shape[:2]
        Mx = get_camera_transform_matrix(sc.env.sim, "agentview", h, w); pts = {"obj": np.asarray(sc.o0, np.float64), "eef": np.asarray(o["robot0_eef_pos"], np.float64)}
        if sc.tgt is not None: pts["tgt"] = np.asarray(sc.tgt, np.float64)
        pix = {k: project_points_from_world_to_camera(v[None], Mx, h, w)[0].tolist() for k, v in pts.items()}
        np.savez_compressed(OUT / f"{n[:120]}_ep{ep}.npz", image=im, wrist=np.asarray(o["robot0_eye_in_hand_image"]),
                            meta=json.dumps({"task": n, "ep": ep, "instruction": lang, "obj_name": sc.obj, "region": sc.region, "pix_rowcol": pix, "world": {k: v.tolist() for k, v in pts.items()}}))
        made += 1
    tot += made; print(f"{n[:70]} {made} 枚(init {len(ev)} 本) 物 {sc.obj} 置き場 {sc.region} 例: 物 {np.round(sc.o0, 3).tolist()} 置き場 {None if sc.tgt is None else np.round(sc.tgt, 3).tolist()}", flush=True); sc.env.close()
print("GT_OFF_DONE", tot, flush=True)
