#!/usr/bin/env python3
"""★ 11/06 補正器の学習データ。先生が間違った位置を目指す(誤差は時間とともに縮む)試行を 78 課題で走らせ、手首と正面の画面 + Qwen 相当の最初の見当(固定の誤差)+ 本当の物と置き場所の差を保存。提出物には入らない。
   usage: refine_collect.py --out D --eps 6 --seed 1 --shard k/n"""
import argparse, io, os, re, sys
from pathlib import Path
sys.argv, av = [sys.argv[0]], sys.argv
sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M
sys.argv = av; import numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--eps", type=int, default=6); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--shard", default="0/1"); ap.add_argument("--tasks", default="work/t3lite/gtr_bddl"); ap.add_argument("--stride", type=int, default=3); ap.add_argument("--miss", type=float, default=0.0); ap.add_argument("--init-dir", default=""); ap.add_argument("--init-lo", type=int, default=0); ap.add_argument("--init-n", type=int, default=0); a = ap.parse_args()   # ★ 11/12 --init-dir: 課題名.pruned_init の [lo, lo+n) 番を初期状態に使う(公式の配布 init・公式の置き方で作った init。物差しの 0〜9 番は渡さない)
os.environ.setdefault("MUJOCO_GL", "glfw")
from compe.t3.register import _install_table_contact_guard
_install_table_contact_guard()
def jpg(x):
    b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(x)).save(b, "JPEG", quality=95); return np.frombuffer(b.getvalue(), np.uint8)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(a.seed * 100 + int(a.shard.split("/")[0])); tot = 0
for bp in M.shard_of(sorted(Path(a.tasks).glob("*.bddl")), a.shard):
    try:
        ini = None
        if a.init_dir:
            ip = Path(a.init_dir) / f"{bp.stem}.pruned_init"
            if not ip.exists(): print("init 無し", bp.stem[:60], flush=True); continue
            import torch; ini = list(torch.load(ip, weights_only=False))[a.init_lo:a.init_lo + a.init_n if a.init_n else None]
        sc = M.Scene(bp, ini)
    except BaseException as e: print("環境失敗", bp.stem[:60], type(e).__name__, flush=True); continue
    for ep in range(a.eps):
        ep_id = a.seed * 1000 + ep; fp = out / f"{bp.stem[:120]}_{ep_id}.npz"
        if fp.exists(): continue
        try: sc.reset(ep_id)
        except BaseException as e: print("リセット失敗", bp.stem[:50], type(e).__name__, flush=True); continue
        if not sc.obj or sc.tgt is None: break
        if os.environ.get("RC_VIEW"):   # ★ 11/17 視点の摂動つきで集める(正面のカメラだけ。cam_gen.py と同じ引き方)。RC_VIEW = 摂動を掛ける割合
            import random as _r; from cam_gen import pose as _pose, draw as _draw; _sim = sc.env.sim; _cid = _sim.model.camera_name2id("agentview"); _rr = _r.Random(f"{bp.stem}{ep_id}")
            if not hasattr(sc, "_cam0"): sc._cam0 = (_sim.model.cam_pos[_cid].copy(), _sim.model.cam_quat[_cid].copy())
            _p, _q = _pose(*sc._cam0, *_draw(_rr)) if _rr.random() < float(os.environ["RC_VIEW"]) else sc._cam0
            _sim.model.cam_pos[_cid] = _p; _sim.model.cam_quat[_cid] = _q; _sim.forward(); sc.o["agentview_image"] = np.asarray(sc.env.env._get_observations(force_update=True)["agentview_image"]).copy()
        sig = rng.choice([0.02, 0.04, 0.08]); e0 = rng.normal(0, sig, 3) * [1, 1, .5]; t0 = rng.normal(0, 1.5 * sig, 3) * [1, 1, .5]   # Qwen 相当の固定の誤差
        dr, dt = e0.copy(), t0.copy(); shrink = rng.uniform(.4, .9); miss = rng.random() < a.miss   # ★ 11/07 わざと外して閉じる試行(持ち上げの誤報を学ばせる)
        if miss: dr = np.r_[rng.normal(0, .035, 2), rng.uniform(-.01, .06)]; shrink = 1.0
        T = M.Teacher(); F, W, S, P, Y, L = [], [], [], [], [], []; o0 = sc.o0.copy(); tg = sc.tgt.copy()
        gofs = np.array([0, 0, float(os.environ.get("GOFSZ", .10)) if (os.environ.get("GOFS") and "book" in sc.obj) else 0.0])   # ★ 11/12 提出の形と同じ: 本は中心の 10cm 上(上の縁)を掴みに行く。ラベル(物の中心)と見当は変えない
        yp = M.yaw_plan(sc.obj, M.yaw_of(sc.o[sc.obj + "_quat"])) if os.environ.get("YAWC") else None; qh0 = np.asarray(sc.o["robot0_eef_quat"]).copy(); oyaw = M.yaw_of(sc.o[sc.obj + "_quat"])   # ★ 11/12 YAWC: 回して掴む型(本・フライパン)は先生が手首を回す。補正器が回った手首の画面を初めて見る。th・物の yaw も保存(yaw を当てる学習のラベル)
        if yp: T.th = yp[1]
        if os.environ.get("RIMC") and M.rvis_of(sc.obj): T.rim = ((0.0, 0.0), 0.0); T.rimvis = M.rvis_of(sc.obj)   # ★ 11/11 提出の規則と同じ縁つまみ(椀・皿・マグ、名前で決まる半径・高さ)で寄せる。従来の手本は全部中心掴み → マグの縁の姿勢(物の 12cm 上・横 5cm)を補正器が見たことが無かった
        while sc.t < M.MAXS and not sc.done:
            if sc.t and sc.t % 25 == 0: dr *= shrink; dt *= shrink
            if not miss and sc.t and sc.t % 60 == 0 and rng.random() < .3: dr = rng.normal(0, .05, 3) * [1, 1, .3]
            e = sc.eef(); op = sc.op(); ac = T.act(e, op + dr + gofs, tg + dt, float(sc.o["robot0_gripper_qpos"][0]), o0 + dr + gofs, y=M.hand_yaw(sc.o["robot0_eef_quat"], qh0) if yp else None); ac = ac.copy(); ac[:3] = np.clip(ac[:3] + rng.normal(0, .15, 3), -1, 1)
            if sc.t % a.stride == 0:
                F.append(jpg(sc.o["agentview_image"])); W.append(jpg(sc.o["robot0_eye_in_hand_image"])); S.append(M.rawstate(sc.o)); P.append(np.r_[o0 + e0, tg + t0]); Y.append(np.r_[op - e, tg - e]); L.append(float(op[2] - o0[2] > .02))
            sc.step(ac)
        if F:
            np.savez(fp, f=np.array(F, dtype=object), w=np.array(W, dtype=object), s=np.stack(S).astype(np.float32), p=np.stack(P).astype(np.float32), y=np.stack(Y).astype(np.float32), l=np.array(L, np.float32), e=np.array(S, dtype=np.float32)[:, :0], ok=sc.ok(), lift=sc.lift, th=float(yp[1]) if yp else 0.0, oyaw=float(oyaw)); tot += len(F)
        print(f"{bp.stem[:55]} ep{ep_id} σ{sig} 成功 {sc.ok()} 持ち上げ {sc.lift:.3f} 最接近 {sc.eemin:.3f} step {sc.t} 累計 {tot}", flush=True)
    sc.env.close()
print("COLLECT_DONE", a.shard, tot, flush=True)
