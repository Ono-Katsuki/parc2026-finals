#!/usr/bin/env python
"""★ 10/02 収集ログの行動列をシミュレータで流し直し、毎フレームの物の位置と「何 step 目にどの物に触れたか」を付ける
(ユーザーの指示)。collect_dpo と同じ手順(init[ep]・seed・静止 10 step)で保存した行動を実行する。
シミュレータは決定的なので手先の位置は記録と一致するはず。一致しないエピソード(ee_err > 1mm)は注釈に使わない(meta に残す)。
出力: <out>/<元のファイル名 から .npz を除いたもの>.objpos.npz
  objpos_i: T×物×3(float16、世界座標)、meta: objnames / target_obj / dest_obj / episodes[{steps, t_contact, contact_obj, ee_err, ok}]
使い方: ./venv/bin/python work/annotate_replay.py --pools work/pool_mac_t12,work/pool_mac_t12_rb --out work/objpos_mac_t12 --shard 0/3"""
import argparse, csv, json, os, random, re, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "work"))
from objannot import names_and_getter, goal_objs as _goal_objs2   # ★ 10/02 固定物と行き先の領域も


def goal_objs(goal, names):
    """goal の最初の述語: 第 1 引数 = 動かす物、第 2 引数 = 行き先(領域名なら持ち主の物)。names に無ければ None。"""
    def own(n):
        if n is None:
            return None
        if n in names:
            return n
        m = re.match(r"(.+?_\d+)_", n)
        return m.group(1) if m and m.group(1) in names else None
    for g in goal:   # 動かせる物(names にある)を第 1 引数に持つ最初の述語。コンロ・棚などの固定物は位置の観測が無いので None
        if len(g) > 1 and own(g[1]):
            return own(g[1]), own(g[2]) if len(g) > 2 else None
    return None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc.json"))
    ap.add_argument("--workdir", default="/tmp/annot_wd")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--success-only", action="store_true", help="★10/04 成功エピソードだけ再生(学習の配合は成功だけ。失敗は注釈を付けずに飛ばす)")
    ap.add_argument("--skip-cats", default="", help="★10/04 このカテゴリ(| 区切り)のファイルは飛ばす(例: Language Instructions)")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    k, n = (int(x) for x in a.shard.split("/"))
    files = []
    for p in a.pools.split(","):
        files += sorted(Path(p).glob("*.npz"))
    files = [f for j, f in enumerate(files) if j % n == k]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = [f for f in files if not (out / (f.name[:-4] + ".objpos.npz")).exists()]
    if a.limit:
        files = files[: a.limit]
    metas = {}
    for f in files:
        try:
            metas[f] = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            pass
    files = [f for f in files if f in metas]
    if a.skip_cats:
        _sk = {c.strip() for c in a.skip_cats.split("|") if c.strip()}
        files = [f for f in files if metas[f].get("category") not in _sk]
    tc = json.load(open(a.tc)); suite_of = {t["name"]: (s, t["category"]) for s, L in tc.items() for t in L}
    tids = sorted({metas[f]["task_id"] for f in files if metas[f]["task_id"] in suite_of})
    print(f"ファイル {len(files)} / タスク {len(tids)}(shard {a.shard})", flush=True)
    if not tids:
        return 0
    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    import shutil
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    ins = {metas[f]["task_id"]: metas[f].get("instruction", "") for f in files}
    rows = [{"task_num": i, "task_id": t, "instruction": ins[t], "libero_plus_id": i, "suite": suite_of[t][0],
             "category": suite_of[t][1], "difficulty_level": ""} for i, t in enumerate(tids)]
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    t0 = time.time(); n_ep = n_ok = 0
    for fi, f in enumerate(files, 1):
        m = metas[f]; info = infos.get(m["task_id"])
        if info is None:
            continue
        d = np.load(f, allow_pickle=True)
        eps_m = m["episodes"]; N = len(eps_m); seed0 = int(m.get("seed0", 42)); off = int(m.get("init_off", 0))
        try:
            env = em.create_env(info)
            interest = set(parse_obj_of_interest(info.bddl_file))
            init = em.get_perturbed_init_states(info, PerturbationConfig(), N + off)[off:]
        except Exception as e:
            print(f"[{fi}] 環境失敗 {m['task_id'][:50]} {type(e).__name__}: {str(e)[:60]}", flush=True); continue
        goal = [list(g) for g in env.env.parsed_problem["goal_state"]]
        payload = {}; ep_meta = []; onames = None
        for ep, e in enumerate(eps_m):
            n_ep += 1
            info_e = {"steps": int(e["steps"]), "t_contact": -1, "contact_obj": None, "ee_err": None, "ok": False}
            if a.success_only and not e.get("success"):
                info_e["skip"] = "失敗(--success-only)"; ep_meta.append(info_e); continue
            if (e.get("ris") or 0) > 0 or (e.get("preroll") or 0) > 0 or e.get("kick_steps"):
                info_e["skip"] = "ris/preroll/kick は再現しない"; ep_meta.append(info_e); continue
            if f"action_{ep}" not in d.files:
                ep_meta.append(info_e); continue
            acts = np.asarray(d[f"action_{ep}"], np.float32); st = np.asarray(d[f"state_{ep}"], np.float32)
            seed = seed0 + ep
            random.seed(seed); np.random.seed(seed % (2 ** 32))
            env.reset(); env.sim.set_state_from_flattened(init[ep % len(init)]); env.sim.forward()
            dim = env.robots[0].action_dim
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(dim))
            if onames is None:
                onames, okinds, oget = names_and_getter(env, obs)
            p0 = {kk: np.asarray(obs[kk + "_pos"]).copy() for kk, kd in zip(onames, okinds) if kd == "o" and kk not in interest}
            pos = []; err = 0.0; done = False
            for t in range(len(acts)):
                pos.append(oget(obs))
                if t < len(st):
                    err = max(err, float(np.abs(np.asarray(obs["robot0_eef_pos"]) - st[t][:3]).max()))
                obs, _, done, _ = env.step(acts[t])
                if info_e["t_contact"] < 0:
                    for kk, v0 in p0.items():
                        if float(np.sum(np.abs(np.asarray(obs[kk + "_pos"]) - v0))) > 0.001:
                            info_e["t_contact"] = t; info_e["contact_obj"] = kk
                            # 接触した瞬間の手先とその物の距離。15cm 超なら腕が届いていない = 物理(置いた物が落ち着いていない・跳ねる)
                            info_e["ee_dist"] = round(float(np.linalg.norm(np.asarray(obs[kk + "_pos"]) - np.asarray(obs["robot0_eef_pos"]))), 4)
                            info_e["by_robot"] = info_e["ee_dist"] <= 0.15
                            break
                if done:
                    break
            info_e["ee_err"] = round(err, 6); info_e["ok"] = err <= 0.001
            n_ok += int(info_e["ok"])
            payload[f"objpos_{ep}"] = np.stack(pos).astype(np.float16)
            ep_meta.append(info_e)
        env.close()
        if onames is not None:
            tgt, dst = _goal_objs2(goal, onames)
            payload["meta"] = json.dumps({"task_id": m["task_id"], "src_file": f.name, "objnames": onames, "objkinds": okinds, "target_obj": tgt, "dest_obj": dst,
                                          "goal": goal, "interest": sorted(interest), "episodes": ep_meta})
            np.savez_compressed(out / (f.name[:-4] + ".objpos.npz"), **payload)
        if fi % 10 == 0 or fi == len(files):
            print(f"[{fi}/{len(files)}] 一致 {n_ok}/{n_ep} | {(time.time() - t0) / max(n_ep, 1):.1f}秒/本", flush=True)
    print(f"=== ANNOT_DONE 一致 {n_ok}/{n_ep} → {out} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
