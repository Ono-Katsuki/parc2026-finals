#!/usr/bin/env python
"""採用済み成功例の「余裕」を測る(2026-09-21)。衝突特化データ(r2clear)の選抜軸になるかの下見。

方法: servo_teacher と同じ場面再現(task_id + init_states[(seed-seed0) % n])で記録済み行動を開ループ再生し、
      各 step で (a) 手先中心と非対象物中心の距離、(b) mujoco の geom 間距離(手先グリッパ geom ∪ 対象物 geom vs
      非対象物 geom)の最小値を記録する。非対象物の定義は採点と同じ(obs の *_pos で robot0 でも対象物でもない)。
出力: CSV 1 行/エピソード: file, ep, task_id, category, steps, replay_ok(終点 EE が記録と 1cm 以内), disp_max(mm),
      min_center(m), min_geom(m), step_min, obj_min
使い方:
  nice -n 15 ./venv/bin/python work/clearance_probe.py --pool work/pool_mac_t12 --limit 60 --out work/clearance_oft.csv
"""
import argparse, csv, json, os, random, shutil, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))


def geoms_of_bodies(model, body_ids):
    import mujoco
    out = []
    for b in body_ids:
        adr, num = model.body_geomadr[b], model.body_geomnum[b]
        out += list(range(adr, adr + num))
    return [g for g in out if model.geom_contype[g] or model.geom_conaffinity[g]]


def body_subtree(model, root):
    """root とその子孫の body id"""
    ids = [root]
    for b in range(model.nbody):
        p = b
        while p > 0:
            p = model.body_parentid[p]
            if p == root:
                ids.append(b); break
    return sorted(set(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="append", required=True)
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="/tmp/clearance_wd")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--margin", type=float, default=0.06, help="この距離まで検出(上限値がそのまま「余裕十分」)")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    tc = json.load(open(a.tc)); suite_of = {t["name"]: s for s, L in tc.items() for t in L}

    files = []
    for p in a.pool:
        files += sorted(Path(p).glob("*.npz"))
    random.Random(a.seed).shuffle(files)
    metas = {}
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        if m["task_id"] not in suite_of:
            continue
        metas[f] = m
        if a.limit and len(metas) >= a.limit:
            break
    print(f"対象 {len(metas)} ファイル", flush=True)

    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    rows = []; seen = set()
    for f, m in metas.items():
        if m["task_id"] in seen:
            continue
        seen.add(m["task_id"])
        rows.append({"task_num": len(rows), "task_id": m["task_id"], "instruction": m["instruction"],
                     "libero_plus_id": len(rows), "suite": suite_of[m["task_id"]], "category": m["category"], "difficulty_level": ""})
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    import mujoco
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}

    outf = open(a.out, "w", newline="")
    W = csv.DictWriter(outf, ["file", "ep", "task_id", "category", "steps", "replay_ok", "end_err_mm", "disp_max_mm",
                              "min_center", "min_geom", "step_min", "obj_min", "min_geom_pre", "min_geom_post"])
    W.writeheader(); t0 = time.time(); n_ep = 0
    for fi, (f, m) in enumerate(metas.items(), 1):
        tid = m["task_id"]; info = infos.get(tid)
        if info is None:
            continue
        d = np.load(f, allow_pickle=True); seed0 = int(m.get("seed0", 42))
        cand = [(i, e) for i, e in enumerate(m["episodes"])
                if e.get("success") and not e.get("collided") and not e.get("kick_steps") and not e.get("preroll", 0)
                and not e.get("ris", 0) and f"state_{i}" in d.files and f"action_{i}" in d.files][: a.per_task]
        if not cand:
            continue
        try:
            interest = set(parse_obj_of_interest(info.bddl_file))
            env = em.create_env(info)
            n_init = max(int(e.get("seed", seed0)) - seed0 for _, e in cand) + 1
            init = em.get_perturbed_init_states(info, PerturbationConfig(), max(n_init, 1))
        except Exception as e:
            print(f"[{fi}] 環境失敗 {tid[:50]} {type(e).__name__}: {str(e)[:80]}", flush=True); continue
        for i, e in cand:
            try:
                st = np.asarray(d[f"state_{i}"], np.float32); ac = np.asarray(d[f"action_{i}"], np.float32)
                idx = int(e.get("seed", seed0)) - seed0
                env.reset(); sim = env.sim; sim.set_state_from_flattened(init[idx % len(init)]); sim.forward()
                # reset で sim が作り直される可能性があるので毎回引き直す
                model = sim.model._model; data = sim.data._data
                bname = lambda b: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
                grip_bodies = [b for b in range(model.nbody) if (bname(b) or "").startswith("gripper0")]
                obj_body = {}
                for b in range(model.nbody):
                    n = bname(b) or ""
                    if n.endswith("_main"):
                        obj_body[n[:-5]] = b
                dim = env.robots[0].action_dim
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
                others = [k[:-4] for k in obs if k.endswith("_pos") and not k.startswith("robot0")
                          and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest]
                p0 = {k: np.asarray(obs[k + "_pos"]).copy() for k in others}
                A_bodies = list(grip_bodies)
                for o in interest:
                    if o in obj_body:
                        A_bodies += body_subtree(model, obj_body[o])
                gA_grip = set(geoms_of_bodies(model, grip_bodies))
                gA_int = {o: set(geoms_of_bodies(model, body_subtree(model, obj_body[o]))) for o in interest if o in obj_body}
                gB = {}
                for o in others:
                    if o in obj_body:
                        for g in geoms_of_bodies(model, body_subtree(model, obj_body[o])):
                            gB[g] = o
                # ★ 距離は接触検出の margin で測る(mj_geomDistance はメッシュ同士で 0 を返す)。
                #   gap=margin にすると検出だけされて力は出ない(動力学は不変。end_err で確認)。
                for g in list(gA_grip) + [g for S in gA_int.values() for g in S] + list(gB):
                    model.geom_margin[g] = a.margin; model.geom_gap[g] = a.margin
                if np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - st[0, :3]) > 0.005:
                    W.writerow(dict(file=f.name, ep=i, task_id=tid, category=m["category"], steps=len(ac), replay_ok=0,
                                    end_err_mm="", disp_max_mm="", min_center="", min_geom="", step_min="", obj_min="",
                                    min_geom_pre="", min_geom_post="")); continue
                pint0 = {o: np.asarray(obs[o + "_pos"]).copy() for o in interest if o + "_pos" in obs}
                minc = 9.0; ming = a.margin; smin = -1; omin = ""; disp = 0.0
                ming_pre = a.margin; ming_post = a.margin; grasped = False
                for t in range(len(ac)):
                    obs, _, done, _ = env.step(ac[t])
                    eef = np.asarray(obs["robot0_eef_pos"])
                    if not grasped and ac[t, 6] > 0 and t > 5:
                        grasped = True
                    for o in others:
                        c = obs.get(o + "_pos")
                        if c is None:
                            continue
                        disp = max(disp, float(np.sum(np.abs(np.asarray(c) - p0[o]))))
                        minc = min(minc, float(np.linalg.norm(eef - np.asarray(c))))
                    # 動いた対象物(持ち上げ中)だけ A に入れる。置いてある対象物が隣の物と接しているのは場面の性質
                    moving = {o for o, q in pint0.items() if np.linalg.norm(np.asarray(obs[o + "_pos"]) - q) > 0.01}
                    A = set(gA_grip)
                    for o in moving:
                        A |= gA_int.get(o, set())
                    for ci in range(data.ncon):
                        c = data.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
                        if (g1 in A and g2 in gB) or (g2 in A and g1 in gB):
                            dg = float(c.dist); o = gB.get(g2, gB.get(g1))
                            if dg < ming:
                                ming, smin, omin = dg, t, o
                            if grasped:
                                ming_post = min(ming_post, dg)
                            else:
                                ming_pre = min(ming_pre, dg)
                    if done:
                        break
                end_err = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - st[min(t, len(st) - 1), :3]))
                W.writerow(dict(file=f.name, ep=i, task_id=tid, category=m["category"], steps=t + 1,
                                replay_ok=int(end_err < 0.02 and disp <= 0.001), end_err_mm=round(end_err * 1000, 1),
                                disp_max_mm=round(disp * 1000, 3), min_center=round(minc, 4), min_geom=round(ming, 4),
                                step_min=smin, obj_min=omin, min_geom_pre=round(ming_pre, 4), min_geom_post=round(ming_post, 4)))
                n_ep += 1
            except Exception as ex:
                print(f"    再生失敗 {type(ex).__name__}: {str(ex)[:80]}", flush=True)
        outf.flush()
        print(f"[{fi}/{len(metas)}] {m['category'][:10]} {tid[:45]} 累計 {n_ep} 本 {(time.time()-t0)/max(n_ep,1):.1f}s/本", flush=True)
        try:
            env.close()
        except Exception:
            pass
    outf.close()
    print("CLEARANCE_PROBE_DONE", n_ep, flush=True)


if __name__ == "__main__":
    main()
