#!/usr/bin/env python3
"""★ 11/19 什器の場面を摂動つき(視点・照明/背景・ノイズ)で撮る。gt_fx.py(什器の点 A・B・型・向き)+ gt_view.py(見た目の変種とカメラの振り)。
   根拠: 什器の網 fx_net は場面を丸ごと抜くと 214/570 を誤る(場面ごと覚える)。手元は素の 12 課題だけ → 同じ場面でも見え方の違う画を足す。
   usage: gt_fx_v.py <出力の置き場> <分割 k/n> [init の本数=8] [1 init あたりの視点数=5]   env: NVIS(見た目の種類、既定 4)・GVSEED・GV_NOISE(既定 0.3)・GV_EP0(既定 10)   印 GTFXV_DONE"""
import os, sys, re, json, random, numpy as np
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, "work/t3lite"); import fx4 as F; sys.argv = _av; M = F.M
sys.path.insert(0, "work/teacher"); import teacher_x as TX; probs, _, noises = TX.vis_pool(); PN = float(os.environ.get("GV_NOISE", .3))
from cam_gen import pose, draw
from PIL import Image
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm, project_points_from_world_to_camera as proj
from libero.libero.envs.env_wrapper import motion_blur, gaussian_blur, zoom_blur, fog, glass_blur
def noisy(im, nz):
    f, s = ((motion_blur, nz), (gaussian_blur, nz - 10), (zoom_blur, nz - 20), (fog, nz - 30), (glass_blur, nz - 40))[(nz - 1) // 10]
    return np.asarray(f(Image.fromarray(im), severity=s)).astype(np.uint8)
out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); k, n = [int(t) for t in _av[2].split("/")]; NE = int(_av[3]) if len(_av) > 3 else 8; NV = int(_av[4]) if len(_av) > 4 else 5
stems = [x for x in sorted(F.BENCH) if x.startswith("F_")][k::n]; tmp = Path(os.environ.get("CAMGEN_TMP", f"/tmp/t3gtfxv{k}")); tmp.mkdir(exist_ok=True); tot = 0; E0 = int(os.environ.get("GV_EP0", 10))
for stem in stems:
    bp = F.BD / (stem + ".bddl"); r = random.Random(stem + os.environ.get("GVSEED", "")); txt = bp.read_text(); m = re.match(r"\(define \(problem (\S+)\)", txt); fam = re.search(r"(Kitchen|Living_Room|Study)", m.group(1))
    lang = re.search(r"\(:language\s+(.*?)\)", txt, re.S).group(1).strip()
    for vi in range(int(os.environ.get("NVIS", 4))):   # 0: 素の見た目 / 1〜: 照明か背景の変種
        if (out / f"{stem[:110]}__{vi}.ok").exists(): continue
        src = bp
        if vi and fam and probs.get(fam.group(1)):
            q = r.choice(sorted(probs[fam.group(1)])); src = tmp / bp.name; src.write_text(txt.replace(m.group(1), q, 1))
        try: sc = M.Scene(src) if src is bp else M.Scene(src, inits=None); sc.ends = M.TX().end_states(F.BENCH[stem]["source"])
        except BaseException as e: print("  作れない", stem[:60], vi, type(e).__name__, str(e)[:80], flush=True); continue
        made = 0; nm = None
        for ep in range(NE):
            try: sc.reset(E0 + NE * vi + ep); mode, A, B, yt = F.points(sc)
            except BaseException as e: print("  reset 失敗", stem[:60], type(e).__name__, str(e)[:60], flush=True); break
            if not mode: break
            nm = F.name_of(sc, A); sim = sc.env.sim; cid = sim.model.camera_name2id("agentview"); p0 = sim.model.cam_pos[cid].copy(); q0 = sim.model.cam_quat[cid].copy()
            pts = {"obj": np.asarray(A, np.float64), "tgt": np.asarray(B, np.float64), "eef": np.asarray(sc.o["robot0_eef_pos"], np.float64)}
            for j in range(NV):
                v = draw(r) if j else (0, 0, 100, 0, 0); p, q = pose(p0, q0, *v); sim.model.cam_pos[cid] = p; sim.model.cam_quat[cid] = q; sim.forward()   # j=0 は既定の視点(見た目だけ違う画)
                o = sc.env.env._get_observations(force_update=True); im = np.asarray(o["agentview_image"]).copy(); h, w = im.shape[:2]; Mx = gcm(sim, "agentview", h, w)
                pix = {kk: proj(vv[None], Mx, h, w)[0].tolist() for kk, vv in pts.items()}
                if not (0 <= pix["obj"][0] < h and 0 <= pix["obj"][1] < w) or im.mean() < 8: continue   # 触れる点が画面の外・真っ黒な描画は例にしない
                nz = r.choice(noises) if (noises and r.random() < PN) else 0
                if nz: im = noisy(im, nz)
                np.savez_compressed(out / f"{stem[:110]}__{vi}_e{ep}_v{j}.npz", image=im, wrist=np.asarray(o["robot0_eye_in_hand_image"]), cm=Mx,
                                    meta=json.dumps({"task": stem, "ep": E0 + NE * vi + ep, "vis": vi, "view": list(v), "noise": nz, "instruction": lang, "obj_name": nm.replace(" ", "_"), "region": "", "mode": mode, "yaw": yt, "pix_rowcol": pix, "world": {kk: vv.tolist() for kk, vv in pts.items()}}))
                made += 1
            sim.model.cam_pos[cid] = p0; sim.model.cam_quat[cid] = q0; sim.forward()
        sc.env.close(); (out / f"{stem[:110]}__{vi}.ok").write_text(str(made)); tot += made; print(stem[2:70], vi, made, nm, flush=True)
print("GTFXV_DONE", tot, flush=True)
