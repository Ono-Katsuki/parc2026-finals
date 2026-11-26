#!/usr/bin/env python3
"""π₀.₅ 方策の**自己ロールアウト**を公式 T3 4 タスクの場面で回し、
**成功 ∧ 非衝突** のエピソードだけを我々の npz プール形式（rh_official と同じ v15 スキーマ）
で保存する。次の学習（手続きデモ＋自己合成）の教師にする。

評価ループは work/eval_t3_policy.py をそのまま流用（init 注入 → zero action 10step →
contact guard 付き公式 success / 非対象物 L1 変位 > 1mm = 衝突）。違いは
    * 観測(state 9 次元 = eef_pos+eef_quat+gripper_qpos、sim の生の向きの JPEG)と
      方策が返して実際に env に入れた 7 次元行動を毎 step 記録する
    * rh_official と同じ対象物 xy の --jitter / --goal-jitter（後者は記録のみ、方策は目標を選べない）
    * 成功だけ npz、失敗も指標だけ rollouts.jsonl
    * --resume で既存 npz / jsonl にある (init, rep) を飛ばす

npz スキーマ（work/rh_official.py と同一。oft_gpu/rev_to_dpo.py → dpo_data_loader で読む）:
    meta          : JSON 文字列 {task_id, category, instruction, src_task, src_pool, harvest, episodes[]}
    front_i/wrist_i: object 配列 (T,) の JPEG bytes（sim の生の向き。学習器とサーバが同じ [::-1,::-1] を掛ける）
    state_i       : float32 (T,9)
    action_i      : float32 (T,7)
    episodes[i]   : {ep, init, rep, jitter, seed, success, collided, steps, jerk, sparc, max_disp}

    python work/collect_self_t3.py --server-url http://127.0.0.1:8037 --inits 25 --eps-per-init 4 \
        --jitter 0.03 --out work/pool_t3_self --resume
    python work/collect_self_t3.py --gate-report --out work/pool_t3_self     # sim/サーバ不要
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
CAM = int(os.environ.get("LIBERO_EVAL_CAMERA", "128"))
FIN = Path(os.environ.get("PARC_FIN", str(Path.home() / "dev/PARC2026_final")))
sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "work")); sys.path.insert(0, str(FIN))

# ★ 保存部と bddl 解析は rh_official と**同じ関数**を使う（コピーで分岐させない）
from rh_official import jpg, snap, parse_bddl  # noqa: E402,F401  (jpg は snap 経由で使う)

SIG = np.array([0.336, 0.378, 0.445, 0.039, 0.063, 0.078, 0.999], np.float32)   # chain の分布ゲート
HARVEST = "collect_self_t3_v1"
SUFFIX = "__self.npz"


# ---------------------------------------------------------------- 指標
def jerk_of(acts: np.ndarray) -> float:
    """collect_dpo.py と同じ定義（行動 6ch の 3 階差 RMS / dt^3）。"""
    aj = np.asarray(acts, np.float32)[:, :6]
    if len(aj) < 4:
        return float("nan")
    return float(np.sqrt((np.diff(aj, n=3, axis=0) ** 2).mean()) / 0.05 ** 3)


def sparc_of(states: np.ndarray) -> float:
    try:
        from pipeline.total_score import compute_sparc
        ee = np.asarray(states, np.float32)[:, :3]
        return float(compute_sparc(ee, 0.05)) if len(ee) >= 4 else float("nan")
    except Exception:
        return float("nan")


def gate_stats(acts: list[np.ndarray]) -> dict:
    """chain_pi_t3_official.sh の分布ゲートと同じ集計（|z|>5 の割合、チャネル別）。"""
    if not acts:
        return {"z5": float("nan"), "frames": 0, "ch": {}}
    A = np.concatenate([np.asarray(x, np.float64) for x in acts])
    Z = np.abs(A[:, :6] / SIG[:6])
    ch = {nm: {"z_med": round(float(np.median(Z[:, i])), 3), "z_max": round(float(Z[:, i].max()), 2),
               "pct_gt5": round(100 * float((Z[:, i] > 5).mean()), 3)}
          for i, nm in enumerate(["x", "y", "z", "roll", "pitch", "yaw"])}
    return {"z5": round(100 * float((Z > 5).mean()), 4), "frames": int(len(A)), "ch": ch,
            "grip_pm1": round(100 * float(np.mean(np.abs(np.abs(A[:, 6]) - 1) < 1e-6)), 2)}


# ---------------------------------------------------------------- npz の読み書き（追記型）
def npz_path(out: Path, stem: str) -> Path:
    return out / f"{stem[:110]}{SUFFIX}"


def load_pool(path: Path) -> tuple[dict, dict]:
    """既存 npz → (meta dict, {ep_index: (front, wrist, state, action)})。無ければ空。"""
    if not path.exists():
        return {}, {}
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    eps = {}
    for e in meta.get("episodes", []):
        i = int(e["ep"])
        if f"action_{i}" not in d.files:
            continue
        eps[i] = (d[f"front_{i}"], d[f"wrist_{i}"],
                  np.asarray(d[f"state_{i}"], np.float32), np.asarray(d[f"action_{i}"], np.float32))
    return meta, eps


def save_pool(path: Path, meta: dict, eps: dict) -> None:
    """一時ファイルに書いてから置換（途中で落ちても既存 npz を壊さない）。"""
    payload = {"meta": json.dumps(meta)}
    for i, (fr, wr, st, ac) in sorted(eps.items()):
        payload[f"front_{i}"] = np.asarray(fr, dtype=object)
        payload[f"wrist_{i}"] = np.asarray(wr, dtype=object)
        payload[f"state_{i}"] = np.asarray(st, np.float32)
        payload[f"action_{i}"] = np.asarray(ac, np.float32)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def new_meta(stem: str, lang: str) -> dict:
    return {"task_id": f"t3self_{stem}", "category": "Track3 Self", "instruction": lang,
            "src_task": f"official_t3/{stem}", "src_pool": "official_bddl+pruned_init",
            "harvest": HARVEST, "episodes": []}


def free_gb(path: Path) -> float:
    p = path if path.exists() else path.parent
    return shutil.disk_usage(p).free / 1e9


# ---------------------------------------------------------------- gate-report
def gate_report(out: Path) -> int:
    files = sorted(out.glob(f"*{SUFFIX}"))
    if not files:
        print(f"npz 無し: {out}"); return 1
    all_acts = []
    for f in files:
        meta, eps = load_pool(f)
        acts = [v[3] for v in eps.values()]
        all_acts += acts
        g = gate_stats(acts)
        L = [len(x) for x in acts]
        print(f"{f.name[:70]}: eps {len(eps)} 長さ中央 {np.median(L) if L else 0:.0f} "
              f"|z|>5 {g['z5']}% frames {g['frames']} grip±1 {g.get('grip_pm1')}%")
        for nm, c in g["ch"].items():
            print(f"    {nm:6} |z|中央 {c['z_med']:5.2f} 最大 {c['z_max']:6.2f} %>5 {c['pct_gt5']:.2f}")
    g = gate_stats(all_acts)
    print(json.dumps({"pool": str(out), "files": len(files), "episodes": len(all_acts), **g},
                     ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- 本体
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bddl-dir", default=str(FIN / "compe/t3/assets/bddl_files/libero_t3"))
    ap.add_argument("--init-dir", default=str(FIN / "compe/t3/assets/init_files/libero_t3"))
    ap.add_argument("--tasks", default="", help="bddl stem の部分一致(カンマ区切り)")
    ap.add_argument("--inits", type=int, default=25, help="使う init の本数")
    ap.add_argument("--start-init", type=int, default=0)
    ap.add_argument("--eps-per-init", type=int, default=1, help="init ごとの試行数(seed を変える)")
    ap.add_argument("--jitter", type=float, default=0.03, help="対象物 xy の揺らぎ[m](一様±)。0 で無効")
    ap.add_argument("--goal-jitter", type=float, default=0.0,
                    help="rh_official と同じ引数。方策は置き場を選べないので**記録のみ**(meta に残す)")
    ap.add_argument("--settle-jitter", type=int, default=15, help="jitter 時に足す静定 step(rh_official と同じ)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--server-url", default="http://localhost:8011")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--out", default=str(R / "work/pool_t3_self"))
    ap.add_argument("--min-free-gb", type=float, default=15.0, help="空きがこれを切ったら保存せず停止")
    ap.add_argument("--resume", action="store_true", help="既存 npz/jsonl にある (init, rep) を飛ばす")
    ap.add_argument("--save-every", type=int, default=5, help="成功 N 本ごとに npz を書き直す(0=タスク末尾のみ)")
    ap.add_argument("--gate-report", action="store_true", help="--out の npz を分布ゲートに掛けて集計だけ出す")
    a = ap.parse_args()
    out = Path(a.out)
    if a.gate_report:
        return gate_report(out)
    os.environ.setdefault("MUJOCO_GL", "glfw")

    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    print("★ contact guard 有効（公式と同じ成功判定）", flush=True)
    from libero.libero.envs import OffScreenRenderEnv
    from pipeline.remote_policy import RemotePolicyClient as RemotePolicy
    import torch

    bddls = sorted(Path(a.bddl_dir).glob("*.bddl"))
    if a.tasks:
        pats = [p.strip() for p in a.tasks.split(",") if p.strip()]
        bddls = [b for b in bddls if any(p in b.stem for p in pats)]
    out.mkdir(parents=True, exist_ok=True)
    if free_gb(out) < a.min_free_gb:
        print(f"★ 空き {free_gb(out):.1f}GB < {a.min_free_gb}GB。始めない"); return 2
    jl = out / "rollouts.jsonl"
    pol = RemotePolicy(server_url=a.server_url, timeout_sec=180)

    summary = []
    for bi, bp in enumerate(bddls, 1):
        lang, ooi, goals, half = parse_bddl(bp)
        obj_name, region = goals[0] if goals else ("", "")
        ip = Path(a.init_dir) / f"{bp.stem}.pruned_init"
        if not ip.exists():
            print(f"[{bi}] init 無し {ip.name[:60]}。飛ばす"); continue
        inits = torch.load(ip, weights_only=False)
        path = npz_path(out, bp.stem)
        meta, eps = load_pool(path) if a.resume else ({}, {})
        if not a.resume and path.exists():
            print(f"★ {path.name} が既にある。--resume なしでは上書きしない"); return 3
        if not meta:
            meta = new_meta(bp.stem, lang)
        done_keys = {(int(e["init"]), int(e.get("rep", 0))) for e in meta["episodes"]}
        if a.resume and jl.exists():
            for l in jl.read_text().splitlines():
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                # ★ 失敗した (init, rep) だけ jsonl から飛ばす。成功は npz に入っているかで決める
                #   (成功を jsonl に書いた直後・npz 保存前に落ちた場合に取りこぼさない)
                if r.get("task") == bp.stem and not r.get("success"):
                    done_keys.add((int(r["init"]), int(r.get("rep", 0))))
        n_ep = (max(eps) + 1) if eps else 0
        try:
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=CAM, camera_widths=CAM)
        except Exception as e:
            print(f"[{bi}] 環境作成に失敗 {type(e).__name__}"); continue
        dim = env.robots[0].action_dim
        print(f"\n{'='*80}\n[{bi}/{len(bddls)}] {bp.stem}\n  {lang}\n  goals={goals} 既存 {len(eps)} 本 "
              f"skip {len(done_keys)} 組 jitter={a.jitter}", flush=True)

        # ---- rh_official.reset_to と同じ（init 注入 → 対象物 xy を揺らす → 静定）
        def reset_to(init_i, jit, rng):
            env.reset()
            env.sim.set_state_from_flattened(np.asarray(inits[init_i % len(inits)]))
            env.sim.forward()
            if jit > 0:
                for obj, _ in goals:
                    jn = [j for j in env.sim.model.joint_names if j.startswith(obj)]
                    if not jn:
                        continue
                    ad = env.sim.model.get_joint_qpos_addr(jn[0])[0]
                    env.sim.data.qpos[ad:ad + 2] += rng.uniform(-jit, jit, 2)
                env.sim.forward()
            o = None
            # ★ 公式も zero action を 10step 踏んでから測り始める(rollout.py:171-180)
            for _ in range(10 + (a.settle_jitter if jit > 0 else 0)):
                o, _, _, _ = env.step(np.zeros(dim))
            return o

        rows, zc0 = [], {}
        n_new = n_ok = n_try = n_col = n_to = 0
        t0 = time.time()
        stop = False
        n_trial = a.inits * a.eps_per_init
        for tr in range(n_trial):
            init_i, rep = a.start_init + tr // a.eps_per_init, tr % a.eps_per_init
            if (init_i, rep) in done_keys:
                continue
            ep_seed = a.seed * 1_000_000 + init_i * 1000 + rep     # (seed, init, rep) で決まる
            rng = np.random.default_rng(ep_seed)
            jit = float(a.jitter) if a.jitter > 0 else 0.0
            if jit > 0 and not zc0:
                _o0 = reset_to(init_i, 0.0, rng)
                zc0 = {o_: np.asarray(_o0[f"{o_}_pos"], np.float32).copy() for o_, _ in goals}
            obs = reset_to(init_i, jit, rng)
            n_try += 1
            row = {"task": bp.stem, "init": init_i, "rep": rep, "seed": ep_seed, "jitter": jit}
            if jit > 0 and any(float(np.asarray(obs[f"{_o}_pos"])[2]) < float(zc0[_o][2]) - 0.006
                               for _o, _ in goals):
                # ★ 揺らして皿/トレイ/棚から落ちた初期状態は捨てる(rh_official と同じ)
                row.update({"fail": "jitter", "done": False, "collided": False, "steps": 0})
                rows.append(row)
                with jl.open("a") as fh: fh.write(json.dumps(row) + "\n")
                continue
            try:
                tgt = np.asarray(env.sim.data.get_site_xpos(region)).copy()
            except Exception:
                tgt = None
            o0 = np.asarray(obs.get(f"{obj_name}_pos", np.zeros(3))).copy()
            lift_max = 0.0; ee_min = 9.9
            base0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                     if k.endswith("_pos") and not k.startswith("robot0")
                     and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in ooi}
            pol.reset(instruction=lang, seed=ep_seed)
            front, wrist, states, acts = [], [], [], []
            disp, done, t1 = {}, False, time.time()
            for st in range(a.max_steps):
                act = np.asarray(pol.get_action(obs), np.float32).reshape(-1)[:7]
                f_, w_, s_ = snap(obs)                        # ★ step 前の観測を写し取る
                front.append(f_); wrist.append(w_); states.append(s_); acts.append(act.copy())
                obs, _, done, _ = env.step(np.asarray(act, np.float64))
                for n, p0 in base0.items():
                    c = obs.get(n + "_pos")
                    if c is None: continue
                    d = float(np.sum(np.abs(np.asarray(c) - p0)))
                    if d > disp.get(n, 0.0): disp[n] = d
                op = np.asarray(obs.get(f"{obj_name}_pos", o0))
                lift_max = max(lift_max, float(op[2] - o0[2]))
                ee_min = min(ee_min, float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - op)))
                if done: break
            col = any(v > 0.001 for v in disp.values())
            ok = bool(done) and not col
            timeout = (not done) and (st + 1 >= a.max_steps)
            n_ok += ok; n_col += col; n_to += timeout
            op = np.asarray(obs.get(f"{obj_name}_pos", o0))
            A = np.stack(acts); S = np.stack(states)
            row.update({"done": bool(done), "collided": col, "success": ok, "steps": len(acts),
                        "sec": round(time.time() - t1, 1),
                        "max_disp": max(disp.values()) if disp else 0.0,
                        "obj_moved": float(np.linalg.norm(op - o0)), "obj_lift_max": lift_max,
                        "ee_to_obj_min": ee_min,
                        "obj_to_target": float(np.linalg.norm(op - tgt)) if tgt is not None else -1.0,
                        "obj_to_target0": float(np.linalg.norm(o0 - tgt)) if tgt is not None else -1.0,
                        "jerk": jerk_of(A), "sparc": sparc_of(S),
                        "fail": "" if ok else ("collide" if (done and col) else
                                               "timeout" if timeout else "nodone")})
            rows.append(row)
            with jl.open("a") as fh: fh.write(json.dumps(row) + "\n")
            if ok:
                eps[n_ep] = (front, wrist, S, A)
                meta["episodes"].append({"ep": n_ep, "init": init_i, "rep": rep, "jitter": jit,
                                         "goal_jitter": a.goal_jitter, "seed": ep_seed,
                                         "success": True, "collided": False, "steps": len(acts),
                                         "jerk": row["jerk"], "sparc": row["sparc"],
                                         "max_disp": row["max_disp"]})
                n_ep += 1; n_new += 1
                if a.save_every and n_new % a.save_every == 0:
                    if free_gb(out) < a.min_free_gb:
                        print(f"★ 空き {free_gb(out):.1f}GB < {a.min_free_gb}GB。保存せず停止"); stop = True; break
                    save_pool(path, meta, eps)
            L = [e["steps"] for e in meta["episodes"]]
            print(f"  [{tr+1}/{n_trial}] init{init_i} rep{rep} ok={ok} done={bool(done)} col={col} "
                  f"steps={len(acts)} lift={lift_max:+.3f} ee_min={ee_min:.3f} "
                  f"| 累計 ok {n_ok}/{n_try} 衝突 {n_col} 時間切れ {n_to} 成功長中央 "
                  f"{np.median(L) if L else 0:.0f} {(time.time()-t0)/n_try:.0f}s/本", flush=True)
        env.close()

        if n_new and not stop:
            if free_gb(out) < a.min_free_gb:
                print(f"★ 空き {free_gb(out):.1f}GB < {a.min_free_gb}GB。保存せず停止"); stop = True
            else:
                save_pool(path, meta, eps)
                print(f"  保存 {path} (計 {len(eps)} 本, 新規 {n_new})", flush=True)

        # ---- rh_official と同じ形のまとめ
        acts_all = [v[3] for v in eps.values()]
        stt = {"task": bp.stem, "ok": n_ok, "try": n_try, "col": n_col, "timeout": n_to, "fail": {},
               "len_med": 0, "len_max": 0, "jump": {}, "z5": 0.0, "pool_eps": len(eps)}
        for r in rows:
            if r.get("fail"):
                stt["fail"][r["fail"]] = stt["fail"].get(r["fail"], 0) + 1
        if acts_all:
            L = [len(x) for x in acts_all]
            stt["len_med"] = float(np.median(L)); stt["len_max"] = int(max(L))
            d = np.concatenate([np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1) for x in acts_all])
            stt["jump"]["all"] = round(100 * float(np.mean(d > 0.5)), 3)
            g = gate_stats(acts_all)
            stt["z5"] = g["z5"]; stt["grip_pm1"] = g.get("grip_pm1")
            stt["grip_end_open"] = int(sum(1 for x in acts_all if x[-1, 6] < 0))
            jk = [e["jerk"] for e in meta["episodes"] if e.get("jerk") == e.get("jerk")]
            stt["jerk_med"] = round(float(np.median(jk)), 3) if jk else None
        summary.append(stt)
        print(f"  → 成功 {stt['ok']}/{stt['try']} 衝突 {stt['col']} 時間切れ {stt['timeout']} "
              f"長さ中央 {stt['len_med']:.0f}/最大 {stt['len_max']} 飛び {stt['jump']} |z|>5 {stt['z5']}%", flush=True)
        if stop:
            break

    print("\n=== まとめ ===")
    for s in summary:
        print(json.dumps(s, ensure_ascii=False))
    return 2 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
