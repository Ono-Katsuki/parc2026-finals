#!/usr/bin/env python3
"""★ 11/16 摂動つき(視点・照明/背景・ノイズ)の Qwen の位置当ての学習例を作る(gt_any.py と同じ形式。vlm_ft5.py がそのまま読む)。
   根拠: 提出の形は素で 60/60 の課題が 視点だけ 8/60・照明/背景だけ 32/60・ノイズだけ 24/60。視点だけ + 本当のカメラ行列でも 8/48(最接近 21→9cm)= Qwen の点が見たことのない視点で外れる。
   環境は 1 回作り、カメラの位置・向きだけ書き換えて撮る(cam_gen.py と同じ)。画素の正解はそのときの本当のカメラ行列で投影する。
   usage: gt_view.py <出力の置き場> <分割 k/n> [init の本数=3] [1 init あたりの視点数=5]   env: NVIS(見た目の種類、既定 3)・GVSEED・GV_NOISE(ノイズを掛ける割合、既定 0.3)   印 GTVIEW_DONE"""
import os, sys, re, json, random, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from cam_gen import pose, draw
from PIL import Image
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm, project_points_from_world_to_camera as proj
from libero.libero.envs.env_wrapper import motion_blur, gaussian_blur, zoom_blur, fog, glass_blur
def noisy(im, nz):   # env_wrapper.step と同じ(正面の画だけ)
    f, s = ((motion_blur, nz), (gaussian_blur, nz - 10), (zoom_blur, nz - 20), (fog, nz - 30), (glass_blur, nz - 40))[(nz - 1) // 10]
    return np.asarray(f(Image.fromarray(im), severity=s)).astype(np.uint8)
out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); k, n = [int(t) for t in _av[2].split("/")]; NE = int(_av[3]) if len(_av) > 3 else 3; NV = int(_av[4]) if len(_av) > 4 else 5
sys.path.insert(0, "work/teacher"); import teacher_x as TX; probs, _, noises = TX.vis_pool(); PN = float(os.environ.get("GV_NOISE", .3))
B = [b for b in sorted(Path("work/t3_train").glob("*.bddl")) if re.search(os.environ.get("GV_FILTER", ""), b.stem)][k::n];   # ★ 11/19 GV_FILTER=部屋などの正規表現(居間の置き点が視点つきで 19cm → 居間だけ厚く作る)
tmp = Path(os.environ.get("CAMGEN_TMP", f"/tmp/t3gtview{k}")); tmp.mkdir(exist_ok=True); tot = 0
BENCH = json.load(open("work/t3_train/BENCH.json"))
for bp in B:
    r = random.Random(bp.stem + os.environ.get("GVSEED", "")); txt = bp.read_text(); m = re.match(r"\(define \(problem (\S+)\)", txt); fam = re.search(r"(Kitchen|Living_Room|Study)", m.group(1))
    lang = re.search(r"\(:language\s+(.*?)\)", txt, re.S).group(1).strip()
    for vi in range(int(os.environ.get("NVIS", 3))):   # 0: 素の見た目 / 1〜: 照明か背景の変種
        if (out / f"{bp.stem[:110]}__{vi}.ok").exists(): continue
        src = bp
        if vi and fam and probs.get(fam.group(1)):
            q = r.choice(sorted(probs[fam.group(1)])); src = tmp / bp.name; src.write_text(txt.replace(m.group(1), q, 1))
        try:
            sc = M.Scene(src) if src is bp else M.Scene(src, inits=None)
            if src is not bp: sc.ends = M.TX().end_states(BENCH.get(bp.stem, {}).get("source", "")) if bp.stem[:1] in "AE" else []
        except BaseException as e: print("  作れない", bp.stem[:60], vi, type(e).__name__, str(e)[:80], flush=True); continue
        made = 0
        for ep in range(NE):
            try: sc.reset(int(os.environ.get("GV_EP0", 0)) + NE * vi + ep)   # 大きい番号は終わりの状態の外へ出て物が飛ぶ(110 で高さ 1.65)
            except BaseException as e: print("  reset 失敗", bp.stem[:60], type(e).__name__, flush=True); break
            if not sc.obj or not (float(os.environ.get("GV_ZMIN", 0.5)) < float(sc.o0[2]) < 1.6): continue   # 飛んだ物は例にしない。★ 11/19 居間の卓は低く物の高さ 0.44〜0.49 → 0.5 の下限で居間の大半が 0 枚だった(通ったのは背の高いケチャップ・牛乳・ジュースだけ)→ GV_ZMIN=0.3 で作る
            sim = sc.env.sim; cid = sim.model.camera_name2id("agentview"); p0 = sim.model.cam_pos[cid].copy(); q0 = sim.model.cam_quat[cid].copy()
            pts = {"obj": np.asarray(sc.o0, np.float64), "eef": np.asarray(sc.o["robot0_eef_pos"], np.float64)}
            if sc.tgt is not None: pts["tgt"] = np.asarray(sc.tgt, np.float64)
            for j in range(NV):
                v = draw(r); p, q = pose(p0, q0, *v); sim.model.cam_pos[cid] = p; sim.model.cam_quat[cid] = q; sim.forward()
                o = sc.env.env._get_observations(force_update=True); im = np.asarray(o["agentview_image"]).copy(); h, w = im.shape[:2]; Mx = gcm(sim, "agentview", h, w)
                pix = {kk: proj(vv[None], Mx, h, w)[0].tolist() for kk, vv in pts.items()}
                if not (0 <= pix["obj"][0] < h and 0 <= pix["obj"][1] < w) or im.mean() < 8: continue   # 物が画面の外・真っ黒な描画は例にしない
                nz = r.choice(noises) if (noises and r.random() < PN) else 0
                if nz: im = noisy(im, nz)
                np.savez_compressed(out / f"{bp.stem[:110]}__{vi}_e{ep}_v{j}.npz", image=im, cm=Mx,
                                    meta=json.dumps({"task": bp.stem, "ep": ep, "vis": vi, "view": list(v), "noise": nz, "instruction": lang, "obj_name": sc.obj, "region": sc.region, "pix_rowcol": pix, "world": {kk: vv.tolist() for kk, vv in pts.items()}}))
                made += 1
            sim.model.cam_pos[cid] = p0; sim.model.cam_quat[cid] = q0; sim.forward()
        sc.env.close(); (out / f"{bp.stem[:110]}__{vi}.ok").write_text(str(made)); tot += made; print(bp.stem[:70], vi, made, flush=True)
print("GTVIEW_DONE", tot, flush=True)
