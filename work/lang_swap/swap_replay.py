#!/usr/bin/env python
"""★ 10/02 籠の場面で「同じ場面・指示だけ違う」手本を作る(ユーザーの指示、計画 ①)。
LIBERO-object の籠 10 タスクは置き場所が全部同じ 7 か所で、左手前と中央手前の両方に物がある(片方が対象)。
場面 S(対象 X)で、もう一方の手前の物 Y を取る人手デモ(Y 自身のタスク T_Y のデモ)を再生し、指示と採点を「Y を籠へ」に替える。
  * 場面 S の状態 = S のデモの init。Y の関節とロボットの関節だけ T_Y のデモの init から名前で移す(他の物は S のまま)。
  * 採点 = parsed_problem の goal を Y に差し替えて env の done をそのまま使う。衝突 = Y と籠以外が 1mm 超動いた(X も監視対象)。
  * --with-orig: 同じ変種で S 自身のデモ(元の対象 X・元の指示)も作る = 同じ場面に 2 つの指示の対。
  * 変種は replay_fast と同じく物を動かさないカテゴリ(背景・照明・視点・ノイズ)。物差しと差し替えテストの id は --exclude で外す。
出力は replay_fast と同じ形式(front_i / wrist_i / state_i / action_i + meta)。meta に scene_task / target_task / instruction を残す。"""
import argparse, csv, json, os, random, re, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "work"))
from replay_fast import base_of_name, npz_name, bddl_language  # noqa: E402
from reverse_harvest import snap  # noqa: E402

OTHER = {"alphabet_soup": "salad_dressing", "bbq_sauce": "chocolate_pudding", "butter": "tomato_sauce", "chocolate_pudding": "orange_juice",
         "cream_cheese": "alphabet_soup", "ketchup": "bbq_sauce", "milk": "cream_cheese", "orange_juice": "butter",
         "salad_dressing": "ketchup", "tomato_sauce": "milk"}   # 場面の対象 → もう一方の手前の物(bddl で確認済み、records/2026-09-30/analysis_1002.md)
BASE = "pick_up_the_{}_and_place_it_in_the_basket"
# ★ 置き場所(左手前 A / 中央手前 B)と形。置き場所を入れ替えた手本は、同じ形の物が入れ替え先の場所にあるタスクの人手デモを借りて再生する
SPOT = {**{o: "A" for o in ("alphabet_soup", "butter", "chocolate_pudding", "ketchup", "milk")},
        **{o: "B" for o in ("bbq_sauce", "cream_cheese", "orange_juice", "salad_dressing", "tomato_sauce")}}
SHAPE = {"alphabet_soup": "can", "tomato_sauce": "can", "butter": "box", "chocolate_pudding": "box", "cream_cheese": "box",
         "ketchup": "bottle", "bbq_sauce": "bottle", "salad_dressing": "bottle", "milk": "carton", "orange_juice": "carton"}


def donors(obj: str, spot: str) -> list:
    return [o for o in SPOT if SPOT[o] == spot and SHAPE[o] == SHAPE[obj]]


def swap_instruction(text: str, x: str, y: str) -> str:
    """変種の指示文の中の X の名前を Y に替える。見つからなければ素の型にする。"""
    xs, ys = x.replace("_", " "), y.replace("_", " ")
    if re.search(re.escape(xs), text, flags=re.I):
        return re.sub(re.escape(xs), ys, text, flags=re.I)
    return f"pick up the {ys} and place it in the basket"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(R / "work/pool_human_object"))
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc.json"))
    ap.add_argument("--lp", default=str(Path.home() / "dev/LIBERO-plus"))
    ap.add_argument("--cats", default="Background Textures|Light Conditions|Camera Viewpoints|Sensor Noise")
    ap.add_argument("--variants", type=int, default=6, help="場面ごとの変種数(カテゴリ横断で抽選)")
    ap.add_argument("--per-variant", type=int, default=8, help="変種ごとのデモ本数(変種ごとに別のデモ)")
    ap.add_argument("--with-orig", action="store_true", help="(旧)--modes orig,lswap と同じ")
    ap.add_argument("--pos-method", default="donor", choices=["donor", "warp"],
                    help="置き場所の入れ替えの作り方: donor = 同じ形の物の人手デモを借りる / warp = 籠へ入れる物自身のデモを、"
                         "入れ替えた位置へ軌道を曲げて追う(work/shift_replay.py の record_demo / warp_offsets / track。瓶でも掴める)")
    ap.add_argument("--modes", default="orig,lswap,posX,posY",
                    help="orig=元の対象 X / lswap=もう一方の物 Y(指示を替える)/ posX=X と Y の置き場所を入れ替えて X / posY=入れ替えて Y")
    ap.add_argument("--only", default="", help="場面の対象名(| 区切り)に絞る")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--include", default="", help="★ この一覧の変種だけを使う(プローブ用の別データ。学習の手本の生成では除外した id)")
    ap.add_argument("--exclude-csv", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="/tmp/lang_swap_wd")
    ap.add_argument("--settle", type=int, default=10)
    ap.add_argument("--min-bright", type=float, default=8.0)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    rng = random.Random(a.seed)
    cats = set(a.cats.split("|"))
    excl = set()
    for f in a.exclude:
        excl |= {l.strip() for l in open(f) if l.strip()}
    for f in a.exclude_csv:
        with open(f) as fh:
            excl |= {row.get("task_id", "") for row in csv.DictReader(fh)}
    tc = json.load(open(a.tc))
    incl = {l.strip() for l in open(a.include) if l.strip()} if a.include else None
    variants = {}
    for suite, L in tc.items():
        for t in L:
            if incl is not None and t["name"] not in incl:
                continue
            if t["category"] in cats and t["name"] not in excl:
                variants.setdefault(base_of_name(t["name"]), []).append((t["name"], t["category"], suite))
    demos = {}
    for f in sorted(Path(a.pool).glob("*.npz")):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        demos[m["task_id"]] = (f, m)
    scenes = [x for x in OTHER if not a.only or x in a.only.split("|")]
    plan = []   # (x, y, tid, cat, suite, vk)
    for x in scenes:
        cand = variants.get(BASE.format(x), [])
        bycat = {}
        for v in cand:
            bycat.setdefault(v[1], []).append(v)
        cl = sorted(bycat); rng.shuffle(cl); picks = []; i = 0
        while len(picks) < a.variants and any(bycat[c] for c in cl):
            c = cl[i % len(cl)]; i += 1
            if bycat[c]:
                picks.append(bycat[c].pop(rng.randrange(len(bycat[c]))))
        for vk, (tid, cat, suite) in enumerate(picks):
            plan.append((x, OTHER[x], tid, cat, suite, vk))
    print(f"場面 {len(scenes)} / 変種 {len(plan)} / 変種ごとのデモ {a.per_variant} / モード {a.modes}", flush=True)

    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    import shutil
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    lp = Path(a.lp) / "libero/libero/bddl_files"
    rows = []
    for i, (x, y, tid, cat, suite, _vk) in enumerate(plan):
        p = lp / suite / f"{tid.split('_view_')[0]}.bddl"
        rows.append({"task_num": i, "task_id": tid, "instruction": bddl_language(p) if p.exists() else f"pick up the {x.replace('_', ' ')} and place it in the basket",
                     "libero_plus_id": i, "suite": suite, "category": cat, "difficulty_level": ""})
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    from l90_objects_layout import make_env
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src_envs = {}
    tot = {m_: [0, 0, 0] for m_ in ("orig", "lswap", "posX", "posY")}; t0 = time.time()
    for pi, (x, y, tid, cat, suite, vk) in enumerate(plan, 1):
        info = infos.get(tid)
        if info is None:
            print(f"[{pi}] 未登録 {tid[:60]}", flush=True); continue
        fx, mx = demos[BASE.format(x)]; fy, my = demos[BASE.format(y)]
        dx, dy = np.load(fx, allow_pickle=True), np.load(fy, allow_pickle=True)
        try:
            env = em.create_env(info)
        except Exception as e:
            print(f"[{pi}] 環境失敗 {tid[:50]} {type(e).__name__}: {str(e)[:80]}", flush=True); continue
        inner = env.env
        goal0 = [list(g) for g in inner.parsed_problem["goal_state"]]
        interest0 = set(parse_obj_of_interest(info.bddl_file))
        lang0 = rows[pi - 1]["instruction"]
        modes = [m_ for m_ in a.modes.split(",") if m_]
        for mode in modes:
            tgt = y if mode in ("lswap", "posY") else x            # 籠へ入れる物
            suffix = {"orig": "lorig", "lswap": "lswap", "posX": "lposX", "posY": "lposY"}[mode]
            out_tid = f"{tid}__{suffix}_{tgt}"
            out_name = npz_name(out_tid, ".npz")
            if (out / out_name).exists():
                continue
            goal = [[g[0]] + [f"{tgt}_1" if s_ == f"{x}_1" else s_ for s_ in g[1:]] for g in goal0]
            interest = (interest0 - {f"{x}_1"}) | {f"{tgt}_1"}
            lang = lang0 if tgt == x else swap_instruction(lang0, x, y)
            if mode == "orig":
                donor = x
            elif mode == "lswap":
                donor = y
            elif a.pos_method == "warp":   # 物自身のデモを、入れ替えた位置へ曲げて追う
                donor = tgt
            else:   # 入れ替え先の場所 = もう一方の物の元の場所
                ds = donors(tgt, SPOT[y] if tgt == x else SPOT[x])
                if not ds:
                    print(f"    借り先なし {mode} {tgt}", flush=True); continue
                donor = ds[vk % len(ds)]
            fd, md = demos[BASE.format(donor)]; d_act = dx if donor == x else np.load(fd, allow_pickle=True); n_demo = len(md["episodes"])
            if mode != "orig" and donor not in src_envs:   # ★ warp では X 自身(donor == x)の元の場面も要る
                src_envs[donor] = make_env(lp / "libero_object" / f"{BASE.format(donor)}.bddl")
            inner.parsed_problem["goal_state"] = goal
            n_scene = len(mx["episodes"])
            eps = []; n_try = n_col = 0
            for j in range(a.per_variant):
                i = (vk * a.per_variant + j) % n_demo          # 再生するデモ(swap は T_Y、orig は S)
                js = (vk * a.per_variant + j) % n_scene        # 場面 S の init に使うデモ
                if f"action_{i}" not in d_act.files:
                    continue
                acts = np.asarray(d_act[f"action_{i}"], np.float32)
                if a.max_steps and len(acts) > a.max_steps:
                    continue
                n_try += 1
                try:
                    env.reset()
                    if mode == "orig":
                        env.sim.set_state_from_flattened(np.asarray(dx[f"initstate_{i}"], np.float64))
                    else:
                        env.sim.set_state_from_flattened(np.asarray(dx[f"initstate_{js}"], np.float64)); env.sim.forward()
                        od = inner.objects_dict
                        if mode in ("posX", "posY"):   # X と Y の xy を入れ替える(z と向きはそれぞれの物のまま)
                            jx, jy = od[f"{x}_1"].joints[-1], od[f"{y}_1"].joints[-1]
                            qx, qy = env.sim.data.get_joint_qpos(jx).copy(), env.sim.data.get_joint_qpos(jy).copy()
                            nx, ny = qx.copy(), qy.copy(); nx[:2], ny[:2] = qy[:2], qx[:2]
                            env.sim.data.set_joint_qpos(jx, nx); env.sim.data.set_joint_qpos(jy, ny); env.sim.forward()
                        srcd = src_envs[donor]
                        srcd.sim.set_state_from_flattened(np.asarray(d_act[f"initstate_{i}"], np.float64)); srcd.sim.forward()
                        dst = set(env.sim.model.joint_names)
                        for jn in srcd.sim.model.joint_names:   # ロボットはデモの開始姿勢
                            if jn in dst and (jn.startswith("robot0_") or jn.startswith("gripper0_")):
                                env.sim.data.set_joint_qpos(jn, srcd.sim.data.get_joint_qpos(jn))
                                env.sim.data.set_joint_qvel(jn, srcd.sim.data.get_joint_qvel(jn))
                        if not (mode in ("posX", "posY") and a.pos_method == "warp"):
                            # 籠へ入れる物を、デモの物の開始位置へ(xy と向きはデモ、z は自分の高さ)
                            jt = od[f"{tgt}_1"].joints[-1]; jd = srcd.env.objects_dict[f"{donor}_1"].joints[-1]
                            qt = env.sim.data.get_joint_qpos(jt).copy(); qd = srcd.sim.data.get_joint_qpos(jd)
                            qt[:2] = qd[:2]; qt[3:7] = qd[3:7]
                            env.sim.data.set_joint_qpos(jt, qt)
                    env.sim.forward()
                    dim = env.robots[0].action_dim
                    for _ in range(a.settle):
                        obs, _, _, _ = env.step(np.zeros(dim))
                    if a.min_bright > 0 and float(np.asarray(obs["agentview_image"]).mean()) < a.min_bright:
                        print(f"    暗すぎるので変種ごと捨てる: {tid[-50:]}", flush=True); n_try = 0; break
                    others0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                               if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}
                    dmax = {}; front, wrist, states, acs, opos = [], [], [], [], []; done = False
                    onames = sorted(k[:-4] for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos"))

                    def _rec(o, act):
                        f_, w_, s_ = snap(o); front.append(f_); wrist.append(w_); states.append(s_); acs.append(np.asarray(act, np.float32).copy())
                        opos.append(np.stack([np.asarray(o[n + "_pos"], np.float32) for n in onames]))

                    def _mon(o):
                        for k, v in others0.items():
                            c = o.get(k + "_pos")
                            if c is not None:
                                dmax[k] = max(dmax.get(k, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))
                    if mode in ("posX", "posY") and a.pos_method == "warp":
                        # ★ 物自身のデモを元の場面(T_tgt)で再生して手先の軌道を記録 → 入れ替えた位置へ掴むまでの軌道を曲げて追う
                        from shift_replay import record_demo, find_roles, warp_offsets, track
                        rec = record_demo(srcd, np.asarray(d_act[f"initstate_{i}"], np.float64), acts, a.settle)
                        roles = find_roles(rec) if rec is not None else None
                        if roles is None or not roles["tgt"].startswith(f"{tgt}_1"):
                            if j < 2:
                                print(f"    × {mode} demo{i} 元の場面で再生できない/掴む物が違う", flush=True)
                            continue
                        jt_ = od[f"{tgt}_1"].joints[-1]
                        off = {roles["tgt"]: (np.asarray(env.sim.data.get_joint_qpos(jt_)[:2]) - rec["O"][0][roles["tgt"]][:2])}
                        if roles["dst"]:
                            jb_ = od[roles["dst"].rsplit("_joint", 1)[0]].joints[-1] if roles["dst"].rsplit("_joint", 1)[0] in od else roles["dst"]
                            off[roles["dst"]] = np.asarray(env.sim.data.get_joint_qpos(jb_)[:2]) - rec["O"][0][roles["dst"]][:2]
                        w = warp_offsets(rec, roles, off)
                        obs, done, _st = track(env, obs, rec, roles, w, acts, _rec, _mon)
                    else:
                        for t in range(len(acts)):
                            _rec(obs, acts[t])
                            obs, _, done, _ = env.step(acts[t])
                            _mon(obs)
                            if done:
                                break
                    col = any(v > 0.001 for v in dmax.values()); n_col += int(col)
                    if done and not col:
                        eps.append((front, wrist, states, acs, {"ep": len(eps), "src_ep": i, "scene_ep": js, "seed": int(i), "success": True, "collided": False,
                                                                 "steps": len(acs), "speed": 1.0, "mode": "open", "donor": donor}, np.stack(opos), onames))
                    elif j < 2:
                        top = sorted(dmax.items(), key=lambda kv: -kv[1])[:2]
                        print(f"    × {mode} demo{i} done={done} 動いた {[(k, round(v, 3)) for k, v in top]}", flush=True)
                except Exception as ex:
                    print(f"    再生失敗 {type(ex).__name__}: {str(ex)[:80]}", flush=True)
            inner.parsed_problem["goal_state"] = goal0
            if eps:
                payload = {"meta": json.dumps({
                    "task_id": out_tid, "category": cat, "suite": suite, "instruction": lang,
                    "base_task": BASE.format(y if mode == "swap" else x), "scene_task": tid, "target_task": BASE.format(y if mode == "swap" else x),
                    "lang_pair": suffix, "speed": 1.0, "src_pool": a.pool, "harvest": "lang_swap_v2", "mode": "open", "settle": a.settle,
                    "target_obj": f"{tgt}_1", "dest_obj": "basket_1", "objnames": eps[0][6],
                    "episodes": [e[4] for e in eps]})}
                for k, (fr, wr, st, ac, _, op, _on) in enumerate(eps):
                    payload[f"objpos_{k}"] = np.asarray(op, np.float32)
                    payload[f"front_{k}"] = np.asarray(fr, dtype=object); payload[f"wrist_{k}"] = np.asarray(wr, dtype=object)
                    payload[f"state_{k}"] = np.asarray(st, np.float32); payload[f"action_{k}"] = np.asarray(ac, np.float32)
                np.savez_compressed(out / out_name, **payload)
            tt = tot[mode]; tt[0] += n_try; tt[1] += len(eps); tt[2] += n_col
            print(f"[{pi}/{len(plan)}] {mode} {cat[:8]} {tid[-40:]} 「{lang[:46]}」 ok {len(eps)}/{n_try} 衝突 {n_col} "
                  f"| 累計 " + " ".join(f"{k_} {v_[1]}/{v_[0]}" for k_, v_ in tot.items()) + f" {(time.time()-t0)/60:.0f}分", flush=True)
        env.close()
    for s in src_envs.values():
        s.close()
    print("=== LANG_SWAP_DONE " + " ".join(f"{k_} {v_[1]}/{v_[0]}(衝突 {v_[2]})" for k_, v_ in tot.items()) + f" → {out} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
