#!/usr/bin/env python3
"""★ 11/21 什器の点の読み手(4 本目の Qwen)の教え直し用の画: 什器だけの課題(F_)を、通しの全部重ねと同じ作り方で撮る。データ作り専用。
   根拠(r3x 11/21 11:40): 点だけ ft23k に替えても全部重ね 5/24。残りは点の精度だけ(成功は A の誤差 2cm 未満・今は中央 3.5cm = 机上の「視点 + ノイズ」37.5mm)。
        ft23k の手本 gt_fx_v は自前の組み合わせ(ノイズは 3 割)で、背景/照明 + 視点 + ノイズを必ず全部重ねた画ではない。
   環境は eval_t3_policy.py --cond-hard と同じ TX.make_vis_env(force=True)。1 つの環境(見た目・視点・ノイズの 1 引き)で配置を NJ 個撮る。
   配置: 元の課題の順方向の終わりの状態(TX.end_states)から 1 つ + 腕をホームへ + 物を xy 3cm・yaw 0.35 ずらす(M.Scene.reset と同じ = gt_fx_v と同じ出どころ)。
        4 つに 1 つは work/t3_fx_init の状態(通しの評価が使う 4 本)をそのまま。什器の位置は env.reset の乱数で決まる → env.seed を配置ごとに変える。
   通しの物差しと重ねない: 環境の番号は 7000 + 100*SEED + e(通しは 1000 + ep)、env.seed は SEED*100000 + e*1000 + j(通しは 種*10 + ep = 9510 など)、見た目の引きは 課題名|SEED|e の乱数。
   本当の点は fx_pts.points(評価の測定の口と同じ関数)。保存の欄は gt_fx_v.py と同じ(vlm_ft5.py・fx_qeval.py がそのまま読める)+ cm(本当のカメラ行列)・cond・init の出どころ。
   環境 1 つごとに <課題>__e<e>.ok を書く(途中で止めても続きから)。
   usage: fx_gen7.py <出力 dir> <k/n> [環境の数/課題=30] [配置の数/環境=5] [種=7]   env: VIS_ONLY(bg/view/noise の 1 種だけ残す)・FG_FILTER(課題名の正規表現)   印 FXGEN7_DONE"""
import os, sys, re, json, random, time, numpy as np, torch
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
sys.path.insert(0, "work/teacher"); import teacher_x as TX
import fx_pts as FP
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm
NAME = {("close", "cabinet", 0): "top drawer front", ("close", "cabinet", 1): "bottom drawer front", ("open", "cabinet", 0): "drawer handle", ("open", "cabinet", 1): "drawer handle",
        ("turnon", "stove", 0): "stove knob", ("turnoff", "stove", 0): "stove knob", ("open", "microwave", 0): "microwave handle"}   # fx4.py の NAME と同じ(Qwen の "object" の答え)
out = Path(_av[1]); out.mkdir(parents=True, exist_ok=True); k, n = [int(t) for t in _av[2].split("/")]
NE = int(_av[3]) if len(_av) > 3 else 30; NJ = int(_av[4]) if len(_av) > 4 else 5; SEED = int(_av[5]) if len(_av) > 5 else 7
BD = Path("work/t3lite/fx_bddl"); BENCH = json.load(open(BD / "BENCH.json")); tot = 0; t0 = time.time()
stems = [x for x in sorted(BENCH) if x.startswith("F_") and re.search(os.environ.get("FG_FILTER", ""), x)][k::n]
for stem in stems:
    bp = BD / (stem + ".bddl"); txt = bp.read_text(); lang = re.search(r"\(:language\s+(.*?)\)", txt, re.S).group(1).strip()
    p_, x_ = FP.goal(txt); kind = "cabinet" if "cabinet" in x_ else "stove" if "stove" in x_ else "microwave"
    ends = [np.asarray(s) for s in TX.end_states(BENCH[stem]["source"])]
    ip = Path("work/t3_fx_init") / f"{stem}.pruned_init"; inits = [np.asarray(s) for s in torch.load(ip, weights_only=False)] if ip.exists() else []
    if not ends and not inits: print("  配置の出どころが無い", stem[:60], flush=True); continue
    for e in range(NE):
        okf = out / f"{stem[:110]}__e{e}.ok"
        if okf.exists(): continue
        r = random.Random(f"{stem}|{SEED}|{e}")
        try: env, vtag = TX.make_vis_env(bp, r, 7000 + 100 * SEED + e, force=True)
        except BaseException as ex: print("  作れない", stem[:60], e, type(ex).__name__, str(ex)[:80], flush=True); continue
        v = [float(t) for t in [c for c in vtag.split("|") if re.fullmatch(r"v\d+_\d+_\d+_\d+_\d+", c)][0][1:].split("_")]
        for a in (0, 3, 4): v[a] = v[a] - 360 if v[a] > 180 else v[a]
        nzm = re.search(r"(?:^|\|)n(\d+)(?:$|\|)", vtag); nz = int(nzm.group(1)) if nzm else 0
        dim = env.robots[0].action_dim; ns = env.sim.get_state().flatten().shape[0]; made = 0; stop = False
        for j in range(NJ):
            use_init = bool(inits) and (j % 4 == 3 or not ends)
            src = inits if use_init else ends; i = r.randrange(len(src)); s = src[i]
            if s.shape[0] != ns: continue
            try:
                env.seed(SEED * 100000 + e * 1000 + j); env.reset(); env.sim.set_state_from_flattened(s)
                if use_init: env.sim.forward(); mv = []
                else: M.home_robot(env); env.sim.forward(); mv = TX.jitter_state(env, r, 0.03, 0.35)
                for _ in range(10): o, _, _, _ = env.step(np.zeros(dim))
                if any(float(np.abs(env.sim.data.qpos[a_:a_ + 3] - q_).max()) > .015 for a_, q_ in mv): continue   # ずらしたら転がった・落ちた(Scene.reset と同じ 15mm)
                mode, A, B, yt = FP.points(env.sim, txt)
            except BaseException as ex: print("  reset 失敗", stem[:60], e, j, type(ex).__name__, str(ex)[:60], flush=True); continue
            if not mode: stop = True; break   # 未対応の型(レンジを閉める)は例にしない
            im = np.asarray(o["agentview_image"]); h, w = im.shape[:2]
            if im.mean() < 8: continue   # 真っ黒な描画は例にしない
            Mx = gcm(env.sim, "agentview", h, w); pts = {"obj": np.asarray(A, np.float64), "tgt": np.asarray(B, np.float64), "eef": np.asarray(o["robot0_eef_pos"], np.float64)}
            pix = {}; dep = {}
            for kk, p in pts.items(): q = Mx @ np.append(p, 1.0); pix[kk] = [float(q[1] / q[2]), float(q[0] / q[2])]; dep[kk] = float(q[2])   # (行, 列)。丸めない(cam_gen7.py と同じ)
            if dep["obj"] <= 0 or not (0 <= pix["obj"][0] < h and 0 <= pix["obj"][1] < w): continue   # 触れる点が画面の外
            nm = NAME[(p_, kind, int(kind == "cabinet" and A[2] < 1.0))]
            np.savez_compressed(out / f"{stem[:110]}__e{e}_j{j}.npz", image=im, wrist=np.asarray(o["robot0_eye_in_hand_image"]), cm=Mx,
                                meta=json.dumps({"task": stem, "ep": [e, j], "vis": 1, "view": v, "noise": nz, "cond": vtag, "instruction": lang, "obj_name": nm.replace(" ", "_"), "region": "", "mode": int(mode), "yaw": float(yt),
                                                 "pix_rowcol": pix, "pix_depth": dep, "world": {kk: p.tolist() for kk, p in pts.items()}, "init": ["fx_init" if use_init else "ends", i], "seed": SEED}))
            made += 1
        try: env.close()
        except BaseException: pass
        okf.write_text(str(made)); tot += made
        if e % 5 == 0 or stop: print(f"{stem[2:62]} e{e} {made} 計 {tot} {time.time() - t0:.0f}秒 {vtag[:60]}", flush=True)
        if stop: print("  未対応の型 → この課題は飛ばす", stem[:60], flush=True); break
print("FXGEN7_DONE", tot, flush=True)
