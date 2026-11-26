"""★ 10/05 先生 v1 の共通部品(ユーザーの指示)。
環境(LIBERO-plus の変種 bddl + 状態の注入)・人手デモの照合(切れた名前も)・目標の述語の判定・関節の状態・状態の丸写し。"""
from __future__ import annotations
import csv, json, os, random, re, shutil, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path[:] = [q for q in sys.path if "PARC2026_final" not in q]
for p in (str(R), str(R / "work")):
    if p not in sys.path:
        sys.path.insert(0, p)
HUMAN = R / "work/pool_human_lp40"
STEMS = sorted(p.stem for p in HUMAN.glob("*.npz"))
UNSOLV = [l.strip() for l in open(R / "work/evalcfg/unsolvable_base.txt") if l.strip()]
_TAIL = re.compile(r"(_table_\d+|_tb_\d+|_light_\d+|_language_\d+.*|_level\d+_sample\d+|_add_\d+)$")


def base_of_name(name: str) -> str:
    return _TAIL.sub("", name.split("_view_")[0])


def stem_for(tid: str) -> str | None:
    """task_id → 人手デモの stem。★ 人手のファイル名は 100 字で切れているものがある(SCENE6 は「…_of_the_」で終わる)。"""
    b = base_of_name(tid)
    # ★ 人手のファイル名は 100 字で切れている(SCENE5 は「…_on_the_right」、SCENE6 は「…_of_the_」で終わる)→ 長い stem は前方一致
    c = [s for s in STEMS if b == s or tid.startswith(s + "_") or (len(s) >= 99 and b.startswith(s))]
    return max(c, key=len) if c else None


def family(tid: str) -> str:
    if tid.split("_")[0] in ("KITCHEN", "LIVING", "STUDY"):
        return "libero_10"
    if "basket" in tid:
        return "object"
    if tid.startswith("pick_up_the_black_bowl"):
        return "spatial"
    return "goal"


class Envs:
    """task_id ごとの env を作る(T1_TASKS.csv に書いて register に解決させる。teacher_v0 と同じ手順)。"""
    def __init__(self, task_ids, workdir="/tmp/tv1_wd"):
        tc = json.load(open(R / "work/evalcfg/tc.json"))
        self.suite_of = {t["name"]: (s, t["category"]) for s, L in tc.items() for t in L}
        tids = sorted({t for t in task_ids if t in self.suite_of})
        wd = Path(workdir); wd.mkdir(parents=True, exist_ok=True)
        if not (wd / "compe").exists():
            shutil.copytree(R / "compe", wd / "compe")
        sys.path.insert(0, str(wd))
        rows = [{"task_num": i, "task_id": t, "instruction": "", "libero_plus_id": i, "suite": self.suite_of[t][0],
                 "category": self.suite_of[t][1], "difficulty_level": ""} for i, t in enumerate(tids)]
        with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")
        from pipeline.config import EvalConfig, PerturbationConfig
        from pipeline.environment import EnvironmentManager, parse_obj_of_interest
        self.PC, self.parse_ooi = PerturbationConfig, parse_obj_of_interest
        self.em = EnvironmentManager(EvalConfig())
        self.infos = {i.name: i for i in self.em.get_task_infos("libero_t1")}

    def make(self, tid):
        info = self.infos[tid]
        return info, self.em.create_env(info), set(self.parse_ooi(info.bddl_file))


def base_env(env):
    return getattr(env, "env", env)


def goal_states(env):
    return [tuple(s) for s in base_env(env).parsed_problem["goal_state"]]


def pred_status(env, states=None):
    b = base_env(env)
    out = []
    for s in (states or goal_states(env)):
        try:
            out.append(bool(b._eval_predicate(list(s))))
        except Exception:
            out.append(False)
    return out


def joint_states(env):
    """関節つきの固定物・物(引き出し・扉・つまみ)の関節の値。名前 → 配列。"""
    b = base_env(env); out = {}
    for name, st in getattr(b, "object_states_dict", {}).items():
        try:
            js = st.get_joint_state()
        except Exception:
            continue
        if js is not None and len(np.atleast_1d(js)):
            out[name] = np.atleast_1d(np.asarray(js, np.float64)).copy()
    return out


def body_pose(env, name):
    """物・固定物の本体の位置と姿勢(xyzw)。"""
    b = base_env(env); sim = env.sim
    for key in (name, f"{name}_main"):
        try:
            bid = sim.model.body_name2id(key)
            p = np.asarray(sim.data.body_xpos[bid], np.float64).copy()
            q = np.asarray(sim.data.body_xquat[bid], np.float64)   # wxyz
            return p, np.array([q[1], q[2], q[3], q[0]])
        except Exception:
            pass
    try:
        bid = b.obj_body_id[name]
        p = np.asarray(sim.data.body_xpos[bid], np.float64).copy(); q = np.asarray(sim.data.body_xquat[bid], np.float64)
        return p, np.array([q[1], q[2], q[3], q[0]])
    except Exception:
        return None, None


class Snap:
    """状態を丸ごと写して戻す(teacher_v0 / collect_dpo と同じ範囲: MjData・グリッパの積分器・乱数・timestep)。"""
    def __init__(self, env, obs):
        import mujoco
        self.mj = mujoco; self.env = env; self.rob = base_env(env)
        self.m, self.d = env.sim.model._model, env.sim.data._data
        self.buf = mujoco.MjData(self.m); mujoco.mj_copyData(self.buf, self.m, self.d)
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


def nonint_p0(obs, interest):
    return {k[:-4]: np.asarray(obs[k]).copy() for k in obs
            if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}


def movable_names(obs):
    return sorted(k[:-4] for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos"))


def anchor_names(env):
    """基準になりうるもの全部(物・固定物・領域の site)。object_states_dict の鍵。"""
    return sorted(getattr(base_env(env), "object_states_dict", {}).keys())


def anchor_pose(env, name):
    """物・固定物・site の位置と姿勢(xyzw)。get_geom_state の quat は wxyz なので並べ替える。"""
    st = base_env(env).object_states_dict.get(name)
    if st is None:
        return None
    try:
        g = st.get_geom_state()
        p = np.asarray(g["pos"], np.float64).copy(); q = np.asarray(g["quat"], np.float64)
        if getattr(st, "object_state_type", "") == "site":   # site は transform_utils.mat2quat = xyzw のまま
            return np.concatenate([p, q])
        return np.concatenate([p, [q[1], q[2], q[3], q[0]]])   # 物・固定物の body_xquat は wxyz
    except Exception:
        return None


def anchor_poses(env, names):
    out = np.full((len(names), 7), np.nan)
    for i, n in enumerate(names):
        v = anchor_pose(env, n)
        if v is not None:
            out[i] = v
    return out
