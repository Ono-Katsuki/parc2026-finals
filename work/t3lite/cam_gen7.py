#!/usr/bin/env python3
"""★ 11/20 視点の網(と Qwen)の学習・確かめの画を、通しの全重ねと同じ作り方で撮る。
   環境は eval_t3_policy.py --cond-hard と同じ TX.make_vis_env(force=True)(照明/背景 × 視点 × ノイズ = LIBERO-plus の env_wrapper そのもの)、配置は init の置き場から。
   根拠: 視点の網 cam_net6 は cs60 全重ね(ホーム始まり)で 59/60 合うのに u40 全重ね(腕がホームでない・make_init_synth の配置)は 61/80 外す。
        学習の視点つきの画は Scene.reset(順方向の終わり + ずらし・腕はホーム)の配置だけだった。
   1 つの環境(見た目・視点・ノイズの 1 引き)で配置を NL 個変えて撮る = 同じ視点 × 違う配置(配置と視点が結び付かない)。
   保存は GT_DUMP・gt_view.py と同じ欄(image・meta の pix_rowcol/world/instruction → vlm_ft5.py がそのまま読める)+ cm(本当の行列)・view・cond・init の出どころ・pix_depth。画素は丸めない。
   usage: cam_gen7.py <出力 dir> <k/n> <init dir,...> [環境の数/課題=4] [配置の数/環境=6] [種=7]
   env: VIS_ONLY(bg/view/noise の 1 種だけ残す)・C7_HOME=1(腕をホームへ戻す)・C7_FILTER(課題名の正規表現)
        C7_JYAW=<rad>(★ 11/20 向きの網用: 配置の半分で、物を全部その幅で回して置き直す = TX.jitter_state。静止の 10 step で対象物が 1.5cm 超動いた配置は捨てる)   印 CAMGEN7_DONE
   meta に対象物の yaw[度](M.yaw_of・yaw_collect.py と同じ)と quat を足した(11/20。向きの網 yaw/yawmk・フライパンの網 fpn を全重ねの画で学習し直すため → c7_to_yaw.py で F/P/Y の npz へ)"""
import os, sys, re, json, random, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
sys.path.insert(0, "work/teacher"); import teacher_x as TX
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm
out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); k, n = [int(t) for t in _av[2].split("/")]; DIRS = _av[3].split(",")
NE = int(_av[4]) if len(_av) > 4 else 4; NL = int(_av[5]) if len(_av) > 5 else 6; SEED = int(_av[6]) if len(_av) > 6 else 7; HOME = os.environ.get("C7_HOME") == "1"; JYAW = float(os.environ.get("C7_JYAW", 0) or 0)
B = [b for b in sorted(Path("work/t3_train").glob("*.bddl")) if re.search(os.environ.get("C7_FILTER", ""), b.stem)][k::n]; tot = 0
for bp in B:
    if (out / f"{bp.stem[:110]}.ok").exists(): continue
    St = []
    for d in DIRS:
        ip = Path(d) / f"{bp.stem}.pruned_init"
        if not ip.exists(): continue
        try: St += [(Path(d).name, i, np.asarray(s)) for i, s in enumerate(torch.load(ip, weights_only=False))]
        except Exception as e: print("  init 読めず", ip.name[:60], type(e).__name__, flush=True)
    if not St: continue
    txt = bp.read_text(); lang = re.search(r"\(:language\s+(.*?)\)", txt, re.S).group(1).strip()
    gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", txt, re.S); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
    obj, region = gm[0] if gm else ("", ""); r = random.Random(f"{bp.stem}|{SEED}"); made = 0
    for e in range(NE):
        try: env, vtag = TX.make_vis_env(bp, r, 7000 + 100 * SEED + e, force=True)   # 通しは 1000 + ep を使う(/tmp/t3vis の名前がぶつからない番号)
        except BaseException as ex: print("  作れない", bp.stem[:60], e, type(ex).__name__, str(ex)[:80], flush=True); continue
        v = [float(t) for t in [c for c in vtag.split("|") if re.fullmatch(r"v\d+_\d+_\d+_\d+_\d+", c)][0][1:].split("_")]
        for a in (0, 3, 4): v[a] = v[a] - 360 if v[a] > 180 else v[a]
        dim = env.robots[0].action_dim; ns = env.sim.get_state().flatten().shape[0]
        for j in r.sample(range(len(St)), min(NL, len(St))):
            dn, i, s = St[j]
            if s.shape[0] != ns: continue
            try:
                env.seed(SEED * 100000 + e * 1000 + j); env.reset(); env.sim.set_state_from_flattened(s); env.sim.forward()
                if HOME: M.home_robot(env)
                jit = bool(JYAW) and r.random() < .5
                mv = TX.jitter_state(env, r, 0.0, JYAW) if jit else []
                for _ in range(10): o, _, _, _ = env.step(np.zeros(dim))
                if any(np.linalg.norm(env.sim.data.qpos[a_:a_ + 3] - p_) > .015 for a_, p_ in mv): continue   # 回して置き直したら転がった・落ちた(teacher_x と同じ 15mm)
            except BaseException as ex: print("  reset 失敗", bp.stem[:60], type(ex).__name__, flush=True); continue
            im = np.asarray(o["agentview_image"])
            if im.mean() < 5: continue   # Mac の描画の不具合で真っ黒な画は捨てる
            Mx = gcm(env.sim, "agentview", im.shape[0], im.shape[1]); pts = {"eef": np.asarray(o["robot0_eef_pos"], np.float64)}
            if f"{obj}_pos" in o: pts["obj"] = np.asarray(o[f"{obj}_pos"], np.float64)
            try: pts["tgt"] = np.asarray(env.sim.data.get_site_xpos(region), np.float64).copy()
            except Exception:
                if f"{region}_pos" in o: pts["tgt"] = np.asarray(o[f"{region}_pos"], np.float64)
            pix = {}; dep = {}
            for kk, p in pts.items(): q = Mx @ np.append(p, 1.0); pix[kk] = [float(q[1] / q[2]), float(q[0] / q[2])]; dep[kk] = float(q[2])   # (行, 列) は gt_view.py・vlm_ft5.py と同じ並び(丸めない)。奥行き ≤ 0 はカメラの後ろ
            np.savez_compressed(out / f"{bp.stem[:110]}__e{e}_{dn}_{i}.npz", image=im, cm=Mx, meta=json.dumps({"task": bp.stem, "instruction": lang, "obj_name": obj, "region": region, "pix_rowcol": pix, "pix_depth": dep,
                "world": {kk: p.tolist() for kk, p in pts.items()}, "view": v, "cond": vtag, "init": [dn, i], "home": HOME, "jit": bool(jit), "yaw": (M.yaw_of(o[f"{obj}_quat"]) if f"{obj}_quat" in o else None), "quat": (np.asarray(o[f"{obj}_quat"]).round(5).tolist() if f"{obj}_quat" in o else None), "q": np.asarray(env.sim.data.qpos[env.robots[0]._ref_joint_pos_indexes]).round(3).tolist()}))
            made += 1
        try: env.close()
        except BaseException: pass
    (out / f"{bp.stem[:110]}.ok").write_text(str(made)); tot += made; print(bp.stem[:60], made, tot, flush=True)
print("CAMGEN7_DONE", tot)
