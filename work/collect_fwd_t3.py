#!/usr/bin/env python3
"""T3の素材になる**順方向**デモを、libero_90/libero_10 の素タスクから直接集める。

## なぜ要るか（2026-09-01 の監査の帰結）
逆転デモが作れなかった原因はゲートでも生成器でもなく、**順方向デモが無かった**こと。
`pool_pi05` で T3化できる素タスクは16種・置き場3種だけで、**公式T3が使う tray / shelf は0本**。
一方 libero_90/libero_10 には初期状態つきで **80素タスク・置き場19種**（tray 8 / shelf 8 を含む）
が存在する。これらは LIBERO-plus の task_classification.json に載っていないだけで、
bddl も pruned_init も揃っている。

## なぜ collect_dpo.py を使わないか
`collect_dpo.py` の HTTP 経路は**ルートに独自JSONをPOSTする**自作サーバ(oft_server_ab)向けで、
提出物と同じ `finals_pi/policy_server.py`（`/reset` と `/act`）とは話が通じない（404）。
ここでは公式と同じ `pipeline.remote_policy.RemotePolicyClient` を使う。

## 公式と揃えている点
- **`.pruned_init` を必ず流し込む**（`env.reset()` だけだと物体が落ちた壊れた場面で測ることになる。
  `eval_t3_policy.py` がこれを落としていて、公式4タスクの1本が方策と無関係に必ず0だった）
- 成功 = `done` かつ衝突なし。衝突は obj_of_interest 以外の **毎stepの最大 L1 変位 > 1mm**
- カメラ 128、max_steps 300、contact guard 有効
"""
from __future__ import annotations
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
_STRIP = re.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                    r"|_level\d+_sample\d+|_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$"
                    r"|_noise_\d+$")
FIN = Path(os.environ.get("PARC_FIN", str(Path.home() / "dev/PARC2026_final")))
LIB = Path(os.environ.get("PARC_LIBERO", str(Path.home() / "dev/LIBERO-plus"))) / "libero/libero"
sys.path.insert(0, str(R)); sys.path.insert(0, str(FIN))
CAM = 128


def jpg(img) -> bytes:
    import cv2
    a = np.asarray(img)[::-1]                     # LIBERO は上下反転で返る
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("jpeg 失敗")
    return buf.tobytes()


def pack(frames: list[bytes]) -> np.ndarray:
    """pool 形式: 各フレームを 4バイトの長さ + JPEG で連結する。"""
    return np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in frames), np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(R / "work/evalcfg/tc_t3fwd.json"),
                    help="{suite: [{name, category}]} 形式")
    ap.add_argument("--out", default=str(R / "work/pool_t3_fwd"))
    ap.add_argument("--server-url", default="http://127.0.0.1:8034")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=42)
    # ★ 公式は zero action を **10step** 踏んでから基準位置を取る
    #   (PARC2026_final/pipeline/rollout.py:162-181)。多く取るほど衝突判定が
    #   緩む方向にずれるので、本番と同じ 10 に揃える。
    ap.add_argument("--settle", type=int, default=10,
                    help="初期状態を入れてから基準位置を取るまでの静定step数")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")

    from compe.t1.register import _install_support_contact_guard
    _install_support_contact_guard()
    from libero.libero.envs import OffScreenRenderEnv
    from pipeline.remote_policy import RemotePolicyClient
    import torch

    tc = json.load(open(a.tasks))
    jobs = [(su, it["name"], it.get("category", "")) for su, its in tc.items() for it in its]
    jobs.sort(key=lambda x: (x[2], x[1]))
    if a.limit:
        jobs = jobs[:a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pol = RemotePolicyClient(server_url=a.server_url, timeout_sec=180)
    print(f"収集対象 {len(jobs)} タスク × {a.episodes} = {len(jobs)*a.episodes} 本", flush=True)

    n_ok_all = n_all = 0
    t_start = time.time()
    for ji, (suite, tid, cat) in enumerate(jobs, 1):
        f_out = out / f"{tid[:100]}.npz"
        if f_out.exists():
            print(f"[{ji}/{len(jobs)}] 既にあり {tid[:60]}", flush=True); continue
        bp = LIB / "bddl_files" / suite / f"{tid}.bddl"
        # ★ 摂動タスク(_table_N など)は **bddl は個別だが init は素タスクのものを共有**する。
        #   collect_dpo._candidates も STRIP した名前で init を探している。素で開くと
        #   FileNotFoundError になり、Background/Light 系が丸ごと落ちる
        #   (同型の取りこぼしを reverse_harvest で 57.2% やっている)。
        ip = LIB / "init_files" / suite / f"{tid}.pruned_init"
        if not ip.exists():
            ip = LIB / "init_files" / suite / f"{_STRIP.sub('', tid)}.pruned_init"
        if not bp.exists():
            print(f"[{ji}] bddl 無し {tid[:60]}"); continue
        text = bp.read_text()
        lang = re.search(r"\(:language\s+(.*?)\)\s*\n", text, re.S)
        lang = " ".join(lang.group(1).split()) if lang else ""
        ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split()) \
            if re.search(r"\(:obj_of_interest(.*?)\)", text, re.S) else set()
        try:
            inits = torch.load(ip, weights_only=False) if ip.exists() else None
        except Exception as e:
            print(f"[{ji}] init 読めず {type(e).__name__}"); inits = None
        try:
            env = OffScreenRenderEnv(bddl_file_name=str(bp),
                                     camera_heights=CAM, camera_widths=CAM)
        except Exception as e:
            print(f"[{ji}] 環境失敗 {type(e).__name__}: {str(e)[:90]}", flush=True); continue

        eps, n_ok = [], 0
        for ep in range(a.episodes):
            obs = env.reset()
            # ★ 公式(pipeline/rollout.py:162-164)と同じ手順。これを省くと物体が落ちた
            #   場面で測ることになる（公式4タスクの1本が実際にそうなっていた）。
            if inits is not None and len(inits):
                st = inits[ep % len(inits)]
                env.sim.set_state_from_flattened(np.asarray(st)); env.sim.forward()
            # ★ 初期状態を流し込んだ直後の場面は**静定していない**。1stepで基準位置を取ると、
            #   その後に落ちる物体を「方策が動かした」と誤判定する。実測: alphabet_soup の
            #   ketchup_1 が2エピソードとも**同一の 495.5mm** 変位＝物理の落下で、
            #   これだけで成功 2/2 が 0/2 になっていた(全80タスクが 0/4 だった真因)。
            #   20step 静定させてから基準を取ると衝突判定が消え、done も成立する。
            for _ in range(a.settle):
                obs, _, _, _ = env.step(np.zeros(env.robots[0].action_dim))
            init_pos = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                        if k.endswith("_pos") and not k.startswith("robot0")
                        and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in ooi}
            pol.reset(instruction=lang, seed=a.seed0 + ep)
            fr, wr, sts, acts, dmax = [], [], [], [], {}
            done = False
            for st_i in range(a.max_steps):
                fr.append(jpg(obs["agentview_image"]))
                wr.append(jpg(obs["robot0_eye_in_hand_image"]))
                sts.append(np.concatenate([
                    np.asarray(obs["robot0_eef_pos"], np.float32),
                    np.asarray(obs["robot0_eef_quat"], np.float32),
                    np.asarray(obs["robot0_gripper_qpos"], np.float32)]))
                act = np.asarray(pol.get_action(obs), np.float64)
                acts.append(act.astype(np.float32))
                obs, _, done, _ = env.step(act)
                for n, p0 in init_pos.items():
                    c = obs.get(n + "_pos")
                    if c is None:
                        continue
                    d = float(np.sum(np.abs(np.asarray(c) - p0)))
                    if d > dmax.get(n, 0.0):
                        dmax[n] = d
                if done:
                    break
            col = any(v > 0.001 for v in dmax.values())
            ok = bool(done) and not col
            n_ok += ok; n_ok_all += ok; n_all += 1
            eps.append({"seed": a.seed0 + ep, "success": ok, "collided": col,
                        "max_disp": max(dmax.values()) if dmax else 0.0,
                        "steps": len(acts), "front": fr, "wrist": wr,
                        "state": np.asarray(sts, np.float32),
                        "action": np.asarray(acts, np.float32)})
        env.close()
        if any(e["success"] for e in eps):
            np.savez_compressed(
                f_out,
                meta=json.dumps({"task_id": tid, "suite": suite, "category": cat,
                                 "instruction": lang, "round": 1, "seed0": a.seed0,
                                 "wiring": "server", "max_steps": a.max_steps,
                                 "episodes": [{k: e[k] for k in
                                               ("seed", "success", "collided", "max_disp", "steps")}
                                              for e in eps]}),
                **{f"front_{i}": pack(e["front"]) for i, e in enumerate(eps)},
                **{f"wrist_{i}": pack(e["wrist"]) for i, e in enumerate(eps)},
                **{f"state_{i}": e["state"] for i, e in enumerate(eps)},
                **{f"action_{i}": e["action"] for i, e in enumerate(eps)})
            print(f"[{ji}/{len(jobs)}] {cat[:22]:22s} {tid[:44]:44s} "
                  f"成功 {n_ok}/{a.episodes} → 保存 {f_out.stat().st_size/1e6:.1f}MB", flush=True)
        else:
            nd = sum(1 for e in eps if e["collided"])
            print(f"[{ji}/{len(jobs)}] {cat[:22]:22s} {tid[:44]:44s} "
                  f"成功 0/{a.episodes} (衝突で落ちた {nd}) → 保存しない", flush=True)
    print(f"\n完了: {n_ok_all}/{n_all} 成功 ({n_ok_all/max(n_all,1)*100:.1f}%)、"
          f"{time.time()-t_start:.0f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
