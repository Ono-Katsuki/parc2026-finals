#!/usr/bin/env python
"""★ 10/04 賢い先生 v0(ユーザーの指示)。

R1 の Mac 走行記録(pool_mac_t12 など)のエピソードを、R1 が指を閉じる少し前(t0)まで行動列の再生で戻し、
そこから「シミュレータの本当の位置で計画し、試してから動く」先生が続きを動かす。
  1. 状態を丸ごと写す(mj_copyData + グリッパの積分器 + 乱数 + timestep。get_state だけでは戻らない、b351831)。
  2. 掴む位置の候補(物体中心からの xy オフセット × 高さ)を、手の張り出し(指の並びの向きに ±8cm)が
     周りの物から遠い順に並べ、1 つずつ「最後まで」試す。課題達成かつ非対象物の変位 ≤ 1mm の最初の候補を採る。
     = 先生の判断(どこを掴むか)は、実際に試して確かめた結果。
  3. 動きは rh_official の作法(方向だけサーボ、並進の大きさと回転は同じ基タスクの人手デモから借りる、
     グリッパは ±1、閉じる区間は人手の close を借りる)。上昇 → 真上 → 2 段降下 → 閉じる → 持ち上げ →
     余裕の高さで運搬 → 接地まで降下 → 離して障害物から離れる向きに引く。
対象は 1 段の On / In(spatial のボウル→皿、籠)。出力は先頭(R1 の記録)+ 先生の続きの全エピソードと、
先生の判断(掴む点・段)のラベル。

  ./venv/bin/python work/teacher/teacher_v0.py --pools work/pool_mac_t12 --family spatial --n 6 --out work/teacher/v0
"""
from __future__ import annotations
import argparse, csv, json, os, random, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "work")); sys.path.insert(0, str(R))
from rh_official import servo, replay, retract, retract_dir, load_template, Rec, site_xpos  # noqa: E402
# ★ rh_official は PARC2026_final を sys.path の先頭に入れる。そのままだと pipeline / compe を final 側から読み、
#   T1 のタスク登録が空振りする(10/04 試走 1 回目で info=None)。final を外し、こちらの R を先頭に戻す。
sys.path[:] = [q for q in sys.path if "PARC2026_final" not in q]
sys.path.insert(0, str(R))

HUMAN = R / "work/pool_human_lp40"
# 既存の掴み姿勢キャッシュ(rh_official の探索結果、"<stem>::<obj>": {off, rise, width})をまとめて読む
GCACHE = {}
for _gp in sorted((R / "work/logs").glob("*/grasp_poses.json")):
    try:
        GCACHE.update(json.loads(_gp.read_text()))
    except Exception:
        pass
RULERS = ["t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt", "t1_tasks.txt"]
UNSOLVABLE = [ln.strip() for ln in (R / "work/evalcfg/unsolvable_base.txt").read_text().splitlines() if ln.strip()]


def family(tid: str) -> str:
    if tid.split("_")[0] in ("KITCHEN", "LIVING", "STUDY"):
        return "libero_10"
    if "basket" in tid:
        return "object"
    if tid.startswith("pick_up_the_black_bowl"):
        return "spatial"
    return "goal"


def base_stem(tid: str, stems: list[str]) -> str | None:
    c = [s for s in stems if tid == s or tid.startswith(s + "_")]
    return max(c, key=len) if c else None


class Snap:
    """状態を丸ごと写して戻す(collect_dpo._oracle_hits と同じ範囲)。obs も写しておく。"""
    def __init__(self, env, obs):
        import mujoco
        self.mj = mujoco
        self.env = env
        self.rob = getattr(env, "env", env)
        self.m, self.d = env.sim.model._model, env.sim.data._data
        self.buf = mujoco.MjData(self.m)
        mujoco.mj_copyData(self.buf, self.m, self.d)
        self.ts, self.ct, self.dn = self.rob.timestep, self.rob.cur_time, self.rob.done
        self.grip = [(r.gripper, np.array(r.gripper.current_action, copy=True)) for r in self.rob.robots
                     if hasattr(getattr(r, "gripper", None), "current_action")]
        self.rs = (np.random.get_state(), random.getstate())
        self.obs = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in obs.items()}

    def restore(self):
        self.mj.mj_copyData(self.d, self.m, self.buf)
        self.rob.timestep, self.rob.cur_time, self.rob.done = self.ts, self.ct, self.dn
        for g, ca in self.grip:
            g.current_action = np.array(ca, copy=True)
        np.random.set_state(self.rs[0]); random.setstate(self.rs[1])
        return {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in self.obs.items()}


def finger_axis_xy(quat_xyzw) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot
    y = Rot.from_quat(np.asarray(quat_xyzw, np.float64)).as_matrix()[:, 1][:2]
    n = float(np.linalg.norm(y))
    return y / n if n > 1e-6 else np.array([1.0, 0.0])


def seg_dist(p, a, b) -> float:
    ab = b - a; t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


WIDE = ("bowl", "plate", "pan", "tray", "basket")   # 縁を挟む物


def grasp_candidates(obj_name, obj_xy, fax, obstacles_xy, dzs=(0.015, 0.0, 0.03, -0.015, 0.045)):
    """掴む点の候補。物の形で型の順を変える(10/04 目で見て直した: 紙パックの横に降りて空を掴んでいた)。
      ボウル・皿など縁を挟む物: 指の並び(fax)に沿って縁へずらす(片方の指が内、片方が外)→ 直交 → 中心
      瓶・箱・紙パックなど:     中心 → 指の並びに沿って 1〜2cm → 直交に 1〜2cm
    同じ型の中では、手の張り出し(指の並び ±8cm)が周りの物から遠いほど前、高さは dzs の順。"""
    fax = np.asarray(fax, np.float64); per = np.array([-fax[1], fax[0]])
    wide = any(w in obj_name for w in WIDE)
    raw = []
    if wide:
        for r in (0.03, 0.04, 0.05):
            for v, kind in ((fax, 0), (-fax, 0), (per, 1), (-per, 1)):
                raw += [(kind, k, np.array([r * v[0], r * v[1], dz], np.float32)) for k, dz in enumerate(dzs)]
        raw += [(2, k, np.array([0.0, 0.0, dz], np.float32)) for k, dz in enumerate(dzs)]
    else:
        raw += [(0, k, np.array([0.0, 0.0, dz], np.float32)) for k, dz in enumerate(dzs)]
        for r in (0.01, 0.02):
            for v, kind in ((fax, 1), (-fax, 1), (per, 2), (-per, 2)):
                raw += [(kind, k, np.array([r * v[0], r * v[1], dz], np.float32)) for k, dz in enumerate(dzs)]
    cands = []
    for kind, k, off in raw:
        g = np.asarray(obj_xy, np.float64) + off[:2]
        a, b = g - 0.08 * fax, g + 0.08 * fax
        clr = min([seg_dist(np.asarray(o, np.float64), a, b) for o in obstacles_xy] or [1.0])
        cands.append((clr - 0.02 * kind - 0.004 * k, off))
    cands.sort(key=lambda c: -c[0])
    return cands


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="work/pool_mac_t12")
    ap.add_argument("--family", default="spatial")
    ap.add_argument("--n", type=int, default=6, help="試すエピソード数")
    ap.add_argument("--which", default="fail", help="fail / succ / all(R1 の結果で選ぶ)")
    ap.add_argument("--out", default="work/teacher/v0")
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc.json"))
    ap.add_argument("--workdir", default="/tmp/teacher_wd")
    ap.add_argument("--back", type=int, default=15, help="R1 が閉じる何 step 前で引き継ぐか")
    ap.add_argument("--max-cand", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--above", type=float, default=0.16)
    ap.add_argument("--clear", type=float, default=0.12)
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="", help="<npz の stem>:<ep> をカンマ区切り(その回だけ)")
    # ★ 10/04 v0c: 先生の速さを R1 に合わせる(v0b は並進の大きさが R1 の成功の 6 割、引き継いだ瞬間に 0 から加速 = 急停止)。既定は v0b と同じ
    ap.add_argument("--mag-scale", type=float, default=1.0, help="人手デモから借りる並進の大きさの倍率")
    ap.add_argument("--cont", type=int, default=0, help="1: R1 の直前の速度から引き継ぐ(立ち上がりの ramp を外し、変化は rate_limit だけで滑らかに)")
    ap.add_argument("--near", type=float, default=0.05, help="目標の手前の減速の距離(servo の near)")
    ap.add_argument("--floor", type=float, default=0.15, help="目標の手前の減速の下限(servo の floor)")
    ap.add_argument("--tol-mid", type=float, default=0.0, help=">0: 途中の経由点(rise/approach/transport)の到達判定をこの距離に(止まらずに抜ける)")
    ap.add_argument("--keep-fail", type=int, default=0, help="先生が失敗した回で、最初の K 個の試行の画像を保存(目で見る用)")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in HUMAN.glob("*.npz"))
    ruler = set()
    for rf in RULERS:
        p = R / "work/evalcfg" / rf
        if p.exists():
            ruler |= {ln.split(",")[0].strip() for ln in p.read_text().splitlines() if ln.strip()}

    # ---- エピソードを選ぶ(物差しの task_id は除外、再生の一致した ok だけ)
    fams = set(a.family.split(","))
    picks = []
    for pool in a.pools.split(","):
        for f in sorted(Path(pool).glob("*.npz")):
            side = Path(f"{pool}_objpos") / (f.stem + ".objpos.npz")
            if not side.exists():
                continue
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
            if m["task_id"] in ruler or family(m["task_id"]) not in fams:
                continue
            if any(m["task_id"] == u or m["task_id"].startswith(u + "_") for u in UNSOLVABLE):
                continue   # 人手でも 1mm 規則で解けない基タスク(ラメキン上のボウル・SCENE2 の籠 2 つ)
            ms = json.loads(str(np.load(side, allow_pickle=True)["meta"].item()))
            g = ms.get("goal") or []
            if len(g) != 1 or g[0][0] not in ("on", "in"):
                continue
            for i, e in enumerate(m["episodes"]):
                if not ms["episodes"][i].get("ok"):
                    continue
                if a.which == "fail" and e["success"]: continue
                if a.which == "succ" and not e["success"]: continue
                picks.append((f, i, m, ms))
    if a.only:
        want = {tuple(x.rsplit(":", 1)) for x in a.only.split(",") if x}
        picks = [p_ for p_ in picks if (p_[0].stem, str(p_[1])) in want]
    rng = random.Random(a.seed); rng.shuffle(picks); picks = picks[: a.n]
    print(f"対象 {len(picks)} 本(family={a.family}, which={a.which})", flush=True)
    if not picks:
        return 0

    # ---- 環境(annotate_replay と同じ手順)
    tc = json.load(open(a.tc)); suite_of = {t["name"]: (s, t["category"]) for s, L in tc.items() for t in L}
    tids = sorted({m["task_id"] for _, _, m, _ in picks if m["task_id"] in suite_of})
    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    import shutil
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    ins = {m["task_id"]: m.get("instruction", "") for _, _, m, _ in picks}
    rows = [{"task_num": i, "task_id": t, "instruction": ins[t], "libero_plus_id": i, "suite": suite_of[t][0],
             "category": suite_of[t][1], "difficulty_level": ""} for i, t in enumerate(tids)]
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    from compe.t1.register import _resting_on_static_scene
    from objannot import names_and_getter
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}

    results = []
    t_start = time.time()
    for k, (f, ep, m, ms) in enumerate(picks, 1):
        tid = m["task_id"]; info = infos.get(tid)
        stem = base_stem(tid, stems)
        if info is None or stem is None:
            print(f"[{k}] 飛ばす(info={info is not None}, 人手デモ={stem})", flush=True); continue
        tmpl = load_template(HUMAN, stem, 1.0, a.mag_scale)
        d = np.load(f, allow_pickle=True)
        acts = np.asarray(d[f"action_{ep}"], np.float32); st = np.asarray(d[f"state_{ep}"], np.float32)
        g = acts[:, 6]; ch = np.nonzero(g != g[0])[0]
        t_close = int(ch[0]) if len(ch) else min(60, len(acts) - 1)
        t0 = max(0, t_close - a.back)
        N = len(m["episodes"]); seed0 = int(m.get("seed0", 42)); off0 = int(m.get("init_off", 0))
        env = em.create_env(info)
        interest = set(parse_obj_of_interest(info.bddl_file))
        init = em.get_perturbed_init_states(info, PerturbationConfig(), N + off0)[off0:]
        base = getattr(env, "env", env)
        seed = seed0 + ep
        random.seed(seed); np.random.seed(seed % (2 ** 32))
        env.reset(); env.sim.set_state_from_flattened(init[ep % len(init)]); env.sim.forward()
        dim = env.robots[0].action_dim
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(dim))
        onames, okinds, _oget = names_and_getter(env, obs)
        p0 = {kk: np.asarray(obs[kk + "_pos"]).copy() for kk, kd in zip(onames, okinds) if kd == "o" and kk not in interest}
        pred, obj, region = ms["goal"][0][0], ms["goal"][0][1], ms["goal"][0][2]
        # ---- R1 の記録を t0 まで再生(手先の一致と、t0 までに当てていないことを確かめる)
        err, col0 = 0.0, False
        pre_front, pre_wrist, pre_state = [], [], []
        for t in range(t0):
            err = max(err, float(np.abs(np.asarray(obs["robot0_eef_pos"]) - st[t][:3]).max()))
            obs, _, done, _ = env.step(acts[t])
            if any(float(np.sum(np.abs(np.asarray(obs[kk + "_pos"]) - v))) > 0.001 for kk, v in p0.items()):
                col0 = True
        if err > 0.001 or col0:
            print(f"[{k}] 飛ばす: 再生の誤差 {err*1000:.2f}mm / t0 までに接触 {col0}", flush=True)
            env.close(); continue
        if float(np.asarray(obs["agentview_image"], np.float32).mean()) < 8.0:
            print(f"[{k}] 飛ばす: 正面画像が真っ暗(照明の変種、手本にならない)", flush=True)
            env.close(); continue
        snap = Snap(env, obs)

        def resting(o):
            try:
                return bool(_resting_on_static_scene(base, o))
            except Exception:
                return False

        def sv(*args, **kw):
            """servo に v0c の設定を足す(既定なら従来と同じ呼び出し)"""
            args = list(args)
            if a.cont:
                kw["ramp"] = 1
            kw.setdefault("near", a.near); kw.setdefault("floor", a.floor)
            if a.tol_mid > 0 and args[9] in ("rise", "approach", "transport"):
                args[6] = max(args[6], a.tol_mid)
            return servo(*args, **kw)

        def run_plan(obs, off):
            """off で掴む計画を最後まで実行する。(成功, 衝突, 失敗理由, rec, 変位の最大)"""
            rec = Rec(record=True); dmax = {}
            if a.cont and t0 > 0:   # R1 の直前の並進から引き継ぐ(rate_limit が向きと速さを滑らかに変える)
                rec.prev_tr = np.asarray(acts[t0 - 1][:3], np.float32).copy()

            def watch(o):
                for kk, v in p0.items():
                    c = o.get(kk + "_pos")
                    if c is not None:
                        dd = float(np.sum(np.abs(np.asarray(c) - v)))
                        if dd > dmax.get(kk, 0.0):
                            dmax[kk] = dd

            def collided():
                return any(v > 0.001 for v in dmax.values())
            budget = a.max_steps - t0
            # 0) 閉じていたら開く(R1 が閉じかけの状態から引き継ぐことがある)
            if float(np.asarray(obs["robot0_gripper_qpos"])[0] - np.asarray(obs["robot0_gripper_qpos"])[1]) < 0.06:
                obs = replay(env, obs, rec, np.zeros((6, 7), np.float32), dim, -1.0, "open", watch=watch)
            o0 = np.asarray(obs[f"{obj}_pos"], np.float32).copy()
            ee = np.asarray(obs["robot0_eef_pos"], np.float32).copy()
            hi = max(float(ee[2]), float(o0[2] + a.above))
            # 1) 低い所からは先に真上へ(斜めに出ると周りの物を払う)
            if float(ee[2]) < float(o0[2] + 0.10):
                _ok, obs = sv(env, obs, rec, [ee[0], ee[1], hi], dim, 40, 0.02, -1.0, tmpl, "rise",
                                 amp_cap=0.8, watch=watch, decel=0.006, stall=0.004)
            # 2) 掴む点の真上へ
            ok1, obs = sv(env, obs, rec, [o0[0] + off[0], o0[1] + off[1], hi], dim, 70, 0.03, -1.0, tmpl,
                             "approach", amp_cap=1.0, watch=watch, decel=0.006, stall=0.006)
            # 3) 2 段で降りる(直前に物の位置を読み直す)
            o1 = np.asarray(obs[f"{obj}_pos"], np.float32).copy()
            _b1, obs = sv(env, obs, rec, o1 + off + [0, 0, 0.06], dim, 40, 0.015, -1.0, tmpl, "descend",
                             amp_cap=0.95, watch=watch, decel=0.007, stall=0.010)
            o1 = np.asarray(obs[f"{obj}_pos"], np.float32).copy()
            _b2, obs = sv(env, obs, rec, o1 + off, dim, 40, 0.010, -1.0, tmpl, "descend",
                             amp_cap=0.60, watch=watch, decel=0.007, stall=0.010)
            exy = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], np.float32)[:2] - (o1[:2] + off[:2])))
            if collided(): return False, True, "接近で接触", rec, dmax
            if exy > 0.05: return False, False, "接近", rec, dmax
            # 4) 閉じる(人手の close 区間を借りる)→ 持ち上げ
            obs = replay(env, obs, rec, tmpl[2], dim, 1.0, "grasp", watch=watch)
            ee = np.asarray(obs["robot0_eef_pos"], np.float32).copy()
            _ok3, obs = sv(env, obs, rec, ee + [0, 0, a.lift], dim, 50, 0.012, 1.0, tmpl, "lift",
                              amp_cap=0.9, watch=watch, decel=0.006)
            op = np.asarray(obs[f"{obj}_pos"], np.float32)
            if collided(): return False, True, "掴みで接触", rec, dmax
            if float(op[2] - o0[2]) < 0.03:
                w_ = float(np.asarray(obs["robot0_gripper_qpos"])[0] - np.asarray(obs["robot0_gripper_qpos"])[1])
                return False, False, f"掴み(上{(op[2]-o0[2])*100:.1f}cm 幅{w_*1000:.0f}mm)", rec, dmax
            # 5) 運ぶ: 行き先の真上へ、周りより clear 高く
            goff = np.asarray(obs["robot0_eef_pos"], np.float32) - op
            c = site_xpos(env.sim, region)
            hi2 = max(float(np.asarray(obs["robot0_eef_pos"])[2]), float(c[2] + a.clear + goff[2]))
            tgt = np.array([c[0] + goff[0], c[1] + goff[1], hi2], np.float32)
            ok4, obs = sv(env, obs, rec, tgt, dim, 110, 0.03, 1.0, tmpl, "transport",
                             amp_cap=0.95, watch=watch, decel=0.006)
            if collided(): return False, True, "運搬で接触", rec, dmax
            if not ok4: return False, False, "運搬", rec, dmax
            # 6) 接地まで降りる(On は机/皿に静止、In は行き先の高さ窓)
            low = np.array([tgt[0], tgt[1], c[2] + goff[2] - 0.02], np.float32)

            def landed(o):
                p_ = o.get(f"{obj}_pos")
                if p_ is None: return False
                dz = float(np.asarray(p_)[2] - c[2])
                return (dz < 0.06) if pred == "in" else (dz < 0.09 and resting(obj))
            _s5, obs = sv(env, obs, rec, low + [0, 0, 0.06], dim, 50, 0.012, 1.0, tmpl, "place",
                             amp_cap=0.9, ramp=6, decel=0.008, stop_fn=landed, watch=watch)
            _s6, obs = sv(env, obs, rec, low, dim, 50, 0.008, 1.0, tmpl, "place",
                             amp_cap=0.4, ramp=5, stall=0.004, stop_fn=landed, watch=watch)
            # 7) 離して、障害物から離れる向きに引く(達成で止める)
            dirxy = retract_dir(np.asarray(obs["robot0_eef_pos"])[:2], list(p0.values()))
            obs, done, _u = retract(env, obs, rec, tmpl, dim, dirxy, watch,
                                    max_n=max(4, min(46, budget - len(rec.acts))), stop_fn=lambda o, dn: bool(dn))
            if collided(): return False, True, "置く・離すで接触", rec, dmax
            if not done: return False, False, "未達", rec, dmax
            if len(rec.acts) > budget: return False, False, "時間切れ", rec, dmax
            return True, False, "", rec, dmax

        # ---- 候補を周りの物から遠い順に試す(先生の判断 = 試して確かめた掴む点)
        fax = finger_axis_xy(obs["robot0_eef_quat"])
        others = [np.asarray(obs[kk + "_pos"])[:2] for kk, kd in zip(onames, okinds)
                  if kd in ("o", "f") and kk != obj and (kk + "_pos") in obs]
        cands = grasp_candidates(obj, np.asarray(obs[f"{obj}_pos"])[:2], fax, others)
        tried, chosen, attempts = [], None, []
        t1 = time.time()
        for ci, (clr, off) in enumerate(cands[: a.max_cand]):
            obs = snap.restore()
            ok, col, why, rec, dmax = run_plan(obs, off)
            worst = max(dmax.values()) if dmax else 0.0
            tried.append({"off": [round(float(x), 3) for x in off], "clr": round(float(clr), 3), "ok": ok,
                          "why": why, "steps": len(rec.acts), "worst_mm": round(worst * 1000, 2)})
            if ok:
                chosen = (ci, off, rec); break
            if len(attempts) < a.keep_fail:
                attempts.append((off, why, rec))
        r1 = m["episodes"][ep]
        # ★ 10/04: pool_mac_t12 と _rb に同じ名前で中身の違うファイルがある → 元のプールも残す(名前だけで探すと取り違える)
        res = {"task_id": tid, "file": f.name, "pool": f.parent.name, "ep": ep, "family": family(tid), "category": m["category"],
               "r1": "成功" if r1["success"] else ("衝突" if r1["collided"] else "時間切れ"),
               "t_close_r1": t_close, "t0": t0, "teacher_ok": chosen is not None,
               "chosen": None if chosen is None else tried[chosen[0]], "n_tried": len(tried), "tried": tried,
               "sec": round(time.time() - t1, 1)}
        results.append(res)
        if chosen is not None:
            rec = chosen[2]
            payload = {"meta": json.dumps({**res, "objnames": onames}),
                       "prefix_action": acts[:t0], "prefix_state": st[:t0],
                       "teacher_action": np.stack(rec.acts).astype(np.float32),
                       "teacher_state": np.stack(rec.states).astype(np.float32),
                       "teacher_seg": np.array(rec.seg),
                       "teacher_front": np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.front), np.uint8),
                       "teacher_wrist": np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.wrist), np.uint8)}
            np.savez_compressed(out / f"{f.stem}_ep{ep}.npz", **payload)
        if chosen is None and attempts:
            def _blob(L): return np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in L), np.uint8)
            pay = {"meta": json.dumps({**res, "objnames": onames})}
            for j, (off_, why_, rec_) in enumerate(attempts):
                pay[f"att{j}_front"] = _blob(rec_.front); pay[f"att{j}_wrist"] = _blob(rec_.wrist)
                pay[f"att{j}_seg"] = np.array(rec_.seg); pay[f"att{j}_state"] = np.stack(rec_.states).astype(np.float32)
                pay[f"att{j}_off"] = np.asarray(off_, np.float32)
            np.savez_compressed(out / f"FAIL_{f.stem}_ep{ep}.npz", **pay)
        env.close()
        print(f"[{k}/{len(picks)}] {family(tid):8s} {m['category'][:6]} R1 {res['r1']} t0={t0} → 先生 "
              f"{'成功' if chosen else '失敗'} 候補 {len(tried)} 個 "
              f"{'' if not chosen else 'off=' + str(tried[chosen[0]]['off']) + ' ' + str(tried[chosen[0]]['steps']) + 'step'} "
              f"| 不採用: {[(t['why'], t['worst_mm']) for t in tried if not t['ok']][:4]} {res['sec']}s", flush=True)
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    n_ok = sum(r["teacher_ok"] for r in results)
    print(f"=== 先生 v0: {n_ok}/{len(results)} 成功、{(time.time()-t_start)/max(1,len(results)):.0f} 秒/本 ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
