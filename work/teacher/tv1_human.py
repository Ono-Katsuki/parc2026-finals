#!/usr/bin/env python
"""★ 10/05 人手デモ(pool_human_lp40、基タスクごと 50 本)を LIBERO-plus の変種で再生し、毎 step の
手先(位置・姿勢)・グリッパ指令・動く物の位置/姿勢・関節(引き出し・扉・つまみ)・目標の述語を記録する。
先生 v1 が「人手の区間を、対象の物の座標に合わせて閉ループで追う」ための元データ(work/teacher/hphase/<stem>.npz)。
  ./venv/bin/python work/teacher/tv1_human.py --stems all --n 20
"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tv1_common import R, HUMAN, STEMS, Envs, base_of_name, goal_states, pred_status, joint_states, movable_names, anchor_names, anchor_poses  # noqa: E402

CATS = ("Language Instructions", "Background Textures", "Camera Viewpoints", "Light Conditions", "Sensor Noise")


def variants_for(stem, suite_of):
    out = []
    for name, (s, cat) in suite_of.items():
        if cat not in CATS:
            continue
        b = base_of_name(name)
        if b == stem or (len(stem) >= 99 and b.startswith(stem)):   # 100 字で切れた stem は前方一致
            out.append((CATS.index(cat), name))
    return [n for _, n in sorted(out)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default="all", help="all か、stem の部分文字列を | 区切り")
    ap.add_argument("--n", type=int, default=20, help="基タスクごとに再生するデモ数")
    ap.add_argument("--out", default=str(R / "work/teacher/hphase"))
    ap.add_argument("--workdir", default="/tmp/tv1_human_wd")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    import os; os.environ.setdefault("MUJOCO_GL", "glfw")
    stems = STEMS if a.stems == "all" else [s for s in STEMS if any(k in s for k in a.stems.split("|"))]
    si, sn = (int(x) for x in a.shard.split("/")); stems = [s for i, s in enumerate(stems) if i % sn == si]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tc = json.load(open(R / "work/evalcfg/tc.json")); suite_of = {t["name"]: (s, t["category"]) for s, L in tc.items() for t in L}
    vmap = {s: variants_for(s, suite_of)[:6] for s in stems}
    E = Envs([v for vs in vmap.values() for v in vs], f"{a.workdir}_{si}")
    for stem in stems:
        f_out = out / f"{stem}.npz"
        if f_out.exists():
            print(f"済み {stem[:60]}", flush=True); continue
        d = np.load(HUMAN / f"{stem}.npz", allow_pickle=True); m = json.loads(str(d["meta"]))
        env = None; used = None
        for v in vmap[stem]:
            if v not in E.infos:
                continue
            info, env_, ooi = E.make(v)
            env_.reset()
            try:
                env_.sim.set_state_from_flattened(np.asarray(d["initstate_0"])); env_.sim.forward()
                env, used = env_, v; break
            except ValueError:
                env_.close()
        if env is None:
            print(f"★ 変種が見つからない/状態の次元が合わない {stem[:60]}", flush=True); continue
        gs = goal_states(env); t1 = time.time(); eps = {}
        n_ok = 0
        for i, e in enumerate(m["episodes"][: a.n]):
            if f"action_{i}" not in d.files:
                continue
            acts = np.asarray(d[f"action_{i}"], np.float32)
            env.reset(); env.sim.set_state_from_flattened(np.asarray(d[f"initstate_{i}"])); env.sim.forward()
            dim = env.robots[0].action_dim
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(dim))
            names = movable_names(obs)
            rec = {"eef": [], "quat": [], "grip": [], "pred": [], "obj": [], "objq": [], "joints": [], "anch": []}
            jn = sorted(joint_states(env).keys())
            an = anchor_names(env)
            done = False
            for t in range(len(acts) + 1):
                rec["eef"].append(np.asarray(obs["robot0_eef_pos"], np.float64).copy())
                rec["quat"].append(np.asarray(obs["robot0_eef_quat"], np.float64).copy())
                rec["grip"].append(float(np.asarray(obs["robot0_gripper_qpos"])[0] - np.asarray(obs["robot0_gripper_qpos"])[1]))
                rec["pred"].append(pred_status(env, gs))
                rec["obj"].append(np.stack([np.asarray(obs[f"{k}_pos"], np.float64) for k in names]) if names else np.zeros((0, 3)))
                rec["objq"].append(np.stack([np.asarray(obs.get(f"{k}_quat", np.zeros(4)), np.float64) for k in names]) if names else np.zeros((0, 4)))
                js = joint_states(env); rec["joints"].append(np.concatenate([js[k] for k in jn]) if jn else np.zeros(0))
                rec["anch"].append(anchor_poses(env, an))
                if t == len(acts) or done:
                    break
                obs, _, done, _ = env.step(acts[t])
            T = len(rec["eef"])
            eps[i] = {k: np.asarray(v) for k, v in rec.items()}
            eps[i]["act"] = acts[: T - 1]; eps[i]["done"] = bool(done); n_ok += int(done)
            eps[i]["names"] = np.array(names); eps[i]["jnames"] = np.array(jn); eps[i]["anames"] = np.array(an)
            eps[i]["jdims"] = np.array([len(joint_states(env)[k]) for k in jn])
        env.close()
        pay = {"meta": json.dumps({"stem": stem, "variant": used, "goal": [list(g) for g in gs], "n": len(eps)})}
        for i, ep in eps.items():
            for k, v in ep.items():
                pay[f"{k}_{i}"] = v
        np.savez_compressed(f_out, **pay)
        print(f"{stem[:70]} | 変種 {used[-40:]} | 再生 {len(eps)} 本・達成 {n_ok} | 目標 {gs} | {time.time()-t1:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
