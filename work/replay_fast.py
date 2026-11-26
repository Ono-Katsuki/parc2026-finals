#!/usr/bin/env python
"""人手デモを **速く・摂動場面で** 再生して、T1/T2 用の教師データを作る(2026-09-12)。

replay_human.py(順方向の再生)の拡張:
  * 速度 s(--speeds 1.0,1.5): s=1.0 は行動列をそのまま open-loop 再生(決定的で 100% 通る)。
    s>1 は既定 --mode servo: 1.0 倍速で取った EE 軌道を閉ループで s 倍速追従(目標点は近づいたら進む=腕が出せる最速)。
    ★実測(2026-09-12): OSC の最高速度は飽和行動で 1.25〜1.36cm/step、人手デモは平均 0.95cm/step = 最高速の 75%。
      だから圧縮の余地は 1〜2 割しかない。open-loop 圧縮は 1.5 倍で 10%・2.0 倍で 0%。servo(gain 5) は 1.5 倍で 5/6・0.93×、2.0 倍で 2/6・0.81×。
  * 摂動(--cats): 同じ基タスクの LIBERO-plus 変種(Background / Light / Camera / Sensor Noise / Language)の bddl で env を作り、
    デモの init state を注入して再生。物体配置を変えない摂動なので同じ行動列が通る。カテゴリの多様性はここで稼ぐ。
  * 採用 = done ∧ 非対象物の変位 ≤ 1mm(公式の衝突定義)。meta に speed / category / clip 率を残す。
  * 物差し(--exclude / --exclude-csv)の task_id は変種の候補から除く。
出力は rev/human_replay と同じスキーマ(front_i / wrist_i / state_i / action_i + meta.episodes)。
使い方例:
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_spatial --tc work/evalcfg/tc.json \
     --cats "Background Textures|Light Conditions|Camera Viewpoints|Sensor Noise|Language Instructions" \
     --variants 3 --speeds 1.5,2.0 --per-task 10 --out work/pool_fast_t12 --workdir /tmp/replay_wd --seed 1
"""
import argparse, csv, json, os, random, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "work"))
from reverse_harvest import snap  # noqa: E402

SUF = re.compile(r"(_table_\d+|_light_\d+|_noise_\d+|_language_\d+.*|_level\d+_sample\d+|_view_\d+_\d+_\d+_\d+_\d+_initstate_\d+)$")
# ★ 09/29: SUF は末尾 1 か所しか剥がさないので、Sensor Noise(…_initstate_0_noise_N)1,601 件と
#   _tb_N の Background 486 件が基タスクに結び付かず、黙って変種候補から落ちていた。_view_ で切ってから剥がす。
_TAIL = re.compile(r"(_table_\d+|_tb_\d+|_light_\d+|_language_\d+.*|_level\d+_sample\d+|_add_\d+)$")


def base_of_name(name: str) -> str:
    return _TAIL.sub("", name.split("_view_")[0])


def compress(acts: np.ndarray, s: float) -> tuple[np.ndarray, float]:
    """行動列を s 倍速に。窓 [t, t+s) の並進・回転(0:6)を線形重みで合算、グリッパ(6)は窓末尾。clip 率も返す。"""
    if s <= 1.0:
        return acts.copy(), 0.0
    T = len(acts); out = []; t = 0.0; n_clip = 0; n_tot = 0
    while t < T - 1e-9:
        t2 = min(t + s, T); acc = np.zeros(6, np.float32)
        k = int(np.floor(t))
        while k < t2 and k < T:
            w = min(k + 1, t2) - max(k, t)
            acc += w * acts[k, :6]; k += 1
        g = acts[min(int(np.ceil(t2)) - 1, T - 1), 6]
        n_tot += 6; n_clip += int(np.sum(np.abs(acc) > 1.0))
        out.append(np.concatenate([np.clip(acc, -1.0, 1.0), [g]]).astype(np.float32))
        t = t2
    return np.asarray(out, np.float32), (n_clip / max(n_tot, 1))


def npz_name(tid: str, suffix: str) -> str:
    """★ 09/30 出力ファイル名。以前は tid[:110] で、長い基タスク名だと変種の違い(視点・RIS 番号・ノイズ番号・level)が切れて
    別の変種と同じ名前になり、2 本目以降が「済み」として飛ばされていた(replay_fast)/ 上書きされていた(shift_replay)。
    LIBERO-plus 1,022 変種・LIBERO-90 303 変種が該当しうる。110 字を超える id は切った名前 + id のハッシュにする。
    ★ ちょうど 110 字の id もハッシュ名にする: 素の名前が長い id の旧名(tid[:110])と一致し、「既にある」で黙って飛ばされていた
    (…_noise_4 の名前のファイルに …_noise_41 が入っていた)。ハッシュ名の本体は 109 字なので旧名とは重ならない。"""
    import hashlib
    if len(tid) < 110:
        return f"{tid}{suffix}"
    return f"{tid[:96]}_{hashlib.sha1(tid.encode()).hexdigest()[:12]}{suffix}"


def done_ids(out: Path) -> set:
    """★ 09/30 出力先に既にある (task_id, speed)。ファイル名でなく中身で判定する(旧名の切れた名前でも正しく「済み」になる)。"""
    ids = set()
    for f in out.glob("*.npz"):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        sp = m.get("speed")
        for e in m.get("episodes", [])[:1]:
            sp = e.get("speed", sp)
        ids.add((m.get("task_id"), float(sp if sp is not None else 1.0)))
    return ids


def record_traj(env, d, i, settle):
    """1.0 倍速で open-loop 再生し、EE の位置/姿勢/グリッパ指令の列を取る(画像は取らない)。done でなければ None。"""
    acts = np.asarray(d[f"action_{i}"], np.float32)
    env.reset(); env.sim.set_state_from_flattened(np.asarray(d[f"initstate_{i}"])); env.sim.forward()
    dim = env.robots[0].action_dim
    for _ in range(settle):
        obs, _, _, _ = env.step(np.zeros(dim))
    pos, quat, grip = [], [], []
    done = False
    for t in range(len(acts)):
        pos.append(np.asarray(obs["robot0_eef_pos"], np.float32).copy())
        quat.append(np.asarray(obs["robot0_eef_quat"], np.float32).copy())
        grip.append(float(acts[t, 6]))
        obs, _, done, _ = env.step(acts[t])
        if done:
            break
    if not done:
        return None
    pos.append(np.asarray(obs["robot0_eef_pos"], np.float32).copy())
    quat.append(np.asarray(obs["robot0_eef_quat"], np.float32).copy()); grip.append(grip[-1])
    return np.asarray(pos), np.asarray(quat), np.asarray(grip, np.float32)


def servo_replay(env, obs, traj, s, others0, sink, tol=0.015, hold_max=12, grip_tol=0.008, gain=5.0):
    """デモの EE 軌道を s 倍速で**閉ループ**追従する(open-loop 圧縮は 1.5 倍で 10%、2.0 倍で 0% しか通らなかった)。
    目標点 j は「現在点に十分近づいたら s だけ進む」= 腕が出せる最速で進む。グリッパを閉じる点だけは grip_tol まで寄せてから。
    行動 = 位置誤差/0.05, 回転誤差(世界系、R_goal = R_delta·R_cur)/0.5, [-1,1] に clip。"""
    from robosuite.utils import transform_utils as T
    front, wrist, states, acs = sink
    pos, quat, grip = traj
    N = len(pos) - 1
    dim = env.robots[0].action_dim
    cap = int(N / s * 1.6) + 40
    j = 0.0; hold = 0; done = False; dmax = {}; n_clip = 0
    for _ in range(cap):
        k = min(int(round(j)), N)
        cur = np.asarray(obs["robot0_eef_pos"], np.float32)
        err = pos[k] - cur; dist = float(np.linalg.norm(err))
        Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"])); Rt = T.quat2mat(quat[k])
        aa = T.quat2axisangle(T.mat2quat(Rt @ Rc.T))
        a = np.zeros(dim, np.float32)
        a[:3] = err / 0.05 * gain; a[3:6] = aa / 0.5   # gain 1 だと腕が目標に追いつかず停滞(実測: 1.0 倍速でも demo の 1.27 倍かかる)
        n_clip += int(np.sum(np.abs(a[:6]) > 1.0))
        a[:6] = np.clip(a[:6], -1.0, 1.0)
        # グリッパ: 閉じる遷移は目標に寄ってから。それまでは直前の指令を保つ
        g_prev = grip[max(int(round(j - s)), 0)]
        closing = grip[k] > 0 and g_prev <= 0
        a[6] = g_prev if (closing and dist > grip_tol) else grip[k]
        f_, w_, s_ = snap(obs)
        front.append(f_); wrist.append(w_); states.append(s_); acs.append(a.copy())
        obs, _, done, _ = env.step(a)
        for kk, v in others0.items():
            c = obs.get(kk + "_pos")
            if c is not None:
                dmax[kk] = max(dmax.get(kk, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))
        if done:
            break
        near = dist < (grip_tol if closing else tol)
        if near or hold >= hold_max:
            j = min(j + s, N); hold = 0
        else:
            hold += 1
    return done, dmax, n_clip / max(6 * len(acs), 1)


def bddl_language(p: Path) -> str:
    m = re.search(r"\(:language\s+(.+?)\)", p.read_text(), re.S)
    return " ".join(m.group(1).split()).strip('"') if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="hdf5_to_pool.py の出力(action_i / initstate_i)")
    ap.add_argument("--tc", default=str(R / "work/evalcfg/tc.json"))
    ap.add_argument("--lp", default=str(Path.home() / "dev/LIBERO-plus"))
    ap.add_argument("--cats", default="Background Textures|Light Conditions|Camera Viewpoints|Sensor Noise|Language Instructions")
    ap.add_argument("--variants", type=int, default=3, help="基タスクごとに使う変種の数(カテゴリ横断で抽選)")
    ap.add_argument("--speeds", default="1.5,2.0")
    ap.add_argument("--per-task", type=int, default=10, help="基タスクごとのデモ本数(先頭から)")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--exclude-csv", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="/tmp/replay_fast_wd")
    ap.add_argument("--settle", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="基タスク数の上限(試走用)")
    ap.add_argument("--only", default="", help="基タスク名にこの部分文字列(| 区切り)を含むものだけ(構造的家族の狙い撃ち用)")
    ap.add_argument("--mode", default="servo", choices=["servo", "open"], help="s>1 の再生: servo=EE 軌道を閉ループ追従 / open=行動列を圧縮して open-loop")
    ap.add_argument("--tol", type=float, default=0.015, help="servo: 目標点を進める距離(m)")
    ap.add_argument("--hold-max", type=int, default=12, help="servo: 届かない目標点で粘る step 数")
    ap.add_argument("--gain", type=float, default=5.0, help="servo: 並進ゲイン(err/0.05×gain)。5 で 1.5 倍速 5/6・0.93×、2.0 倍速 2/6・0.81×")
    ap.add_argument("--max-steps", type=int, default=300, help="★09/29: これより長いデモは再生しない(本選の上限。0 で無効)")
    ap.add_argument("--demo-rotate", action="store_true",
                    help="★09/29: 変種ごとに別のデモ(=別の配置)を割り当てる。5 変種 × 10 本で 50 デモを 1 回ずつ使う")
    ap.add_argument("--ris-approach", action="store_true",
                    help="★09/30 RIS 変種: init で消える RIS の姿勢に腕を戻し、デモの開始姿勢へ滑らかに寄せてから再生(work/ris_approach.py)")
    ap.add_argument("--skip-base", default="", help="この一覧の基タスクは再生しない(静止で衝突する基タスクなど)")
    ap.add_argument("--min-bright", type=float, default=0.0,
                    help="★09/29: 静定後の正面画像の平均輝度がこれ未満の変種は捨てる。LIBERO-plus の照明変種には真っ黒(輝度 0)が混ざる")
    ap.add_argument("--annot", action="store_true", help="★10/02 毎フレームの物・固定物・行き先の領域の位置を記録(objpos_i、work/objannot.py)")
    ap.add_argument("--aux-only", action="store_true", help="★10/02 meta に aux_only を付ける(学習で補助課題だけに使い、行動の損失は掛けない)")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    rng = random.Random(a.seed)
    if a.annot:
        from objannot import names_and_getter, goal_objs as _goal_objs
    speeds = [float(x) for x in a.speeds.split(",")]
    cats = set(a.cats.split("|"))

    # 変種の候補: tc.json から、基タスク → {task_id: category}
    tc = json.load(open(a.tc))
    excl = set()
    for f in a.exclude:
        excl |= {l.strip() for l in open(f) if l.strip()}
    for f in a.exclude_csv:
        with open(f) as fh:
            for row in csv.DictReader(fh):
                excl.add(row.get("task_id", ""))
    variants = {}   # base -> list of (task_id, category, suite)
    n_moved = 0
    for suite, L in tc.items():
        for t in L:
            if t["category"] not in cats or t["name"] in excl:
                continue
            # ★ 09/30 Objects Layout の移動型(_level_sample)は人手デモの init をそのまま入れると物体が元の位置に戻り、
            #   摂動の掛かっていない配置に OL の札が付く(09/29 に隔離した ol_moved_prefix と同じ欠陥)。移動型は shift_replay.py で作る
            if t["category"] == "Objects Layout" and "_add_" not in t["name"]:
                n_moved += 1
                continue
            variants.setdefault(base_of_name(t["name"]), []).append((t["name"], t["category"], suite))

    if n_moved:
        print(f"Objects Layout の移動型 {n_moved} 変種は使わない(人手デモの init では物体が元の位置に戻る。shift_replay.py で作る)", flush=True)
    files = sorted(Path(a.pool).glob("*.npz"))
    if a.only:
        keys = [k for k in a.only.split("|") if k]
        files = [f for f in files if any(k in f.name for k in keys)]
    if a.limit:
        files = files[: a.limit]
    metas = {f: json.loads(str(np.load(f, allow_pickle=True)["meta"])) for f in files}
    if a.skip_base:
        skip = {l.strip() for l in open(a.skip_base) if l.strip()}
        n0 = len(files); files = [f for f in files if metas[f]["task_id"] not in skip]
        print(f"--skip-base で {n0 - len(files)} 基タスクを除外", flush=True)

    # 今回使う変種を先に決め、T1_TASKS.csv に登録して env を作れるようにする(replay_human と同じ仕掛け)
    plan = []   # (file, base, task_id, category, suite, 変種の通し番号)
    for f in files:
        base = metas[f]["task_id"]
        cand = variants.get(base, [])
        if not cand:
            print(f"変種なし: {base}", flush=True); continue
        # カテゴリごとに均等に抽選
        bycat = {}
        for v in cand:
            bycat.setdefault(v[1], []).append(v)
        picks = []
        cl = sorted(bycat)
        rng.shuffle(cl)
        i = 0
        n_want = a.variants if a.variants > 0 else sum(len(v) for v in bycat.values())   # 0 = 全変種
        while len(picks) < n_want and any(bycat[c] for c in cl):
            c = cl[i % len(cl)]; i += 1
            if bycat[c]:
                picks.append(bycat[c].pop(rng.randrange(len(bycat[c]))))
        for vk, (tid, cat, suite) in enumerate(picks):
            plan.append((f, base, tid, cat, suite, vk))
    # ★ 09/30 出力先に既にある変種(中身の task_id で判定)は計画から外す = 取りこぼした変種だけを作り直せる
    done_set = done_ids(Path(a.out)) if Path(a.out).exists() else set()   # ★ done は下で env の終了フラグに使うので別名
    n_plan0 = len(plan)
    plan = [p_ for p_ in plan if any((p_[2], float(s_)) not in done_set for s_ in speeds)]
    if n_plan0 != len(plan):
        print(f"出力先に既にある変種 {n_plan0 - len(plan)} を外した(中身の task_id で判定)", flush=True)
    print(f"基タスク {len(files)} / 変種 {len(plan)} / 速度 {speeds}", flush=True)

    wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
    import shutil
    if not (wd / "compe").exists():
        shutil.copytree(R / "compe", wd / "compe")
    sys.path.insert(0, str(wd))
    lp = Path(a.lp) / "libero/libero/bddl_files"
    rows = []
    for i, (f, base, tid, cat, suite, _vk) in enumerate(plan):
        p = lp / suite / f"{tid.split('_view_')[0]}.bddl"
        ins = bddl_language(p) if p.exists() else metas[f]["instruction"]
        rows.append({"task_num": i, "task_id": tid, "instruction": ins, "libero_plus_id": i,
                     "suite": suite, "category": cat, "difficulty_level": ""})
    with open(wd / "compe/t1/T1_TASKS.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.environ["PARC_T1_TASKS_CSV"] = str(wd / "compe/t1/T1_TASKS.csv")

    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tot_try = tot_ok = tot_col = 0; t0 = time.time(); traj_cache = {}
    for pi, (f, base, tid, cat, suite, vk) in enumerate(plan, 1):
        info = infos.get(tid)
        if info is None:
            print(f"[{pi}] 未登録 {tid[:60]}", flush=True); continue
        d = np.load(f, allow_pickle=True); m = metas[f]
        try:
            interest = set(parse_obj_of_interest(info.bddl_file))
            env = em.create_env(info)
            # ★ 09/29 Objects Layout(_add_): 人手デモの init は元タスクの次元なので、そのままは入らない。
            #   変種の init(追加物体は着地済み)を入れてから、元の物体とロボットだけデモの値を関節名で移す。
            ol = None
            if "_add_" in tid:
                import torch
                from l90_objects_layout import make_env, merge_state
                lpl = Path(a.lp) / "libero/libero"
                var_init = np.asarray(torch.load(lpl / "init_files/libero_newobj" / suite / f"{tid}.pruned_init",
                                                 weights_only=False)).reshape(-1)
                ol = (var_init, make_env(lpl / "bddl_files" / suite / f"{base}.bddl"), merge_state)
        except Exception as e:
            print(f"[{pi}] 環境失敗 {tid[:50]} {type(e).__name__}: {str(e)[:80]}", flush=True); continue
        for s in speeds:
            out_name = npz_name(tid, f"__s{s:.1f}.npz")
            if (tid, float(s)) in done_set or (out / out_name).exists():
                continue
            eps = {}; n_try = n_ok = n_col = 0; _ann = {}
            n_demo = len(m["episodes"])
            k_take = min(a.per_task, n_demo) if a.per_task else n_demo
            # ★ 09/29 --demo-rotate: 変種 vk ごとに別のデモを割り当てる(既定は全変種が先頭 per_task 本=同じ配置の繰り返し)
            idxs = [(vk * k_take + j) % n_demo for j in range(k_take)] if a.demo_rotate else list(range(k_take))
            for i in idxs:
                e = m["episodes"][i]
                if f"action_{i}" not in d.files or f"initstate_{i}" not in d.files:
                    continue
                n_try += 1
                try:
                    servo = s > 1.0 and a.mode == "servo"
                    if servo:
                        key = (str(f), i)
                        if key not in traj_cache:
                            traj_cache[key] = record_traj(env, d, i, a.settle)
                        if traj_cache[key] is None:
                            continue
                    acts, clip = compress(np.asarray(d[f"action_{i}"], np.float32), s)
                    if a.max_steps and len(acts) > a.max_steps:   # ★ 09/29: 本選の上限を超える長さは不良品(ユーザーの指示)
                        n_try -= 1   # 試行に数えない(再生していない)
                        continue
                    env.reset()
                    if ol is not None:
                        env.sim.set_state_from_flattened(ol[0]); env.sim.forward()
                        ol[2](ol[1].sim, np.asarray(d[f"initstate_{i}"]), env.sim)
                    else:
                        env.sim.set_state_from_flattened(np.asarray(d[f"initstate_{i}"]))
                    env.sim.forward()
                    # ★ 09/30 --ris-approach: 採点と同じ手順(init → 静止)で RIS のずれが出てから、デモの開始姿勢へ寄せて再生
                    # ★ RIS の有無は名前で見る(組み合わせ変種 Composite にも initstate_N が入る)
                    _m = re.search(r"_initstate_(\d+)", tid)
                    ris = a.ris_approach and bool(_m) and int(_m.group(1)) != 0
                    if ris:
                        from ris_approach import eef_pose, approach
                        p_goal, R_goal = eef_pose(env)   # デモの開始姿勢(init を入れた直後。素のロボットはここから動かない)
                    dim = env.robots[0].action_dim
                    for _ in range(a.settle):
                        obs, _, _, _ = env.step(np.zeros(dim))
                    if ris:   # 静止中に制御器が腕を RIS の姿勢(MountedPanda{N})へ引き、手先が 1〜5cm ずれる(採点でも同じ)
                        ris_move = float(np.linalg.norm(eef_pose(env)[0] - p_goal))
                    if a.min_bright > 0 and float(np.asarray(obs["agentview_image"]).mean()) < a.min_bright:
                        print(f"    暗すぎるので変種ごと捨てる: {tid[-50:]}", flush=True)
                        n_try = 0
                        break
                    others0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                               if k.endswith("_pos") and not k.startswith("robot0")
                               and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}
                    dmax = {}; front, wrist, states, acs = [], [], [], []; done = False
                    opos = []; onames = okinds = oget = None
                    if a.annot:
                        onames, okinds, oget = names_and_getter(env, obs)
                    if servo:
                        done, dmax, clip = servo_replay(env, obs, traj_cache[key], s, others0,
                                                        (front, wrist, states, acs), tol=a.tol, hold_max=a.hold_max, gain=a.gain)
                    else:
                        def _rec(o, act):
                            f_, w_, s_ = snap(o)
                            front.append(f_); wrist.append(w_); states.append(s_); acs.append(np.asarray(act, np.float32).copy())
                            if oget is not None:
                                opos.append(oget(o).astype(np.float16))
                        def _mon(o):
                            for k, v in others0.items():
                                c = o.get(k + "_pos")
                                if c is not None:
                                    dmax[k] = max(dmax.get(k, 0.0), float(np.sum(np.abs(np.asarray(c) - v))))
                        ap = None
                        if ris:
                            obs, done, n_ap, e_p, e_r = approach(env, obs, p_goal, R_goal, _rec, _mon)
                            ap = {"approach_steps": n_ap, "approach_err_mm": round(e_p * 1000, 2),
                                  "approach_err_rad": round(e_r, 4), "ris_move_cm": round(ris_move * 100, 2)}
                        if not done:
                            for t in range(len(acts)):
                                _rec(obs, acts[t])
                                obs, _, done, _ = env.step(acts[t])
                                _mon(obs)
                                if done:
                                    break
                    col = any(v > 0.001 for v in dmax.values()); n_col += int(col)
                    if not done or col:
                        continue
                    if a.max_steps and len(acs) > a.max_steps:   # 寄せ区間を足して 300 step を超えたら採らない
                        continue
                    if a.annot and len(opos) == len(acs):
                        _ann[len(eps)] = (np.stack(opos), onames, okinds)
                    eps[len(eps)] = (front, wrist, states, acs,
                                     {"ep": len(eps), "src_ep": i, "seed": int(e.get("seed", i)), "success": True,
                                      "collided": False, "steps": len(acs), "speed": s, "clip": round(clip, 4),
                                      "mode": ("servo" if servo else ("ris_approach" if ris else "open")),
                                      "src": e.get("src", f"demo_{i}"), **(ap or {})})
                    n_ok += 1
                except Exception as ex:
                    print(f"    再生失敗 {type(ex).__name__}: {str(ex)[:60]}", flush=True)
            if eps:
                _extra = {}
                if a.annot and _ann:
                    _on, _ok = next(iter(_ann.values()))[1:3]
                    _tg, _ds = _goal_objs([list(g) for g in env.env.parsed_problem["goal_state"]], _on)
                    _extra = {"objnames": _on, "objkinds": _ok, "target_obj": _tg, "dest_obj": _ds}
                if a.aux_only:
                    _extra["aux_only"] = True
                payload = {"meta": json.dumps({
                    "task_id": tid, "category": cat, "suite": suite, "instruction": rows[pi - 1]["instruction"],
                    "base_task": base, "speed": s, "src_pool": a.pool, "harvest": "replay_fast_v2", "mode": a.mode, "settle": a.settle, **_extra,
                    "episodes": [v[4] for v in eps.values()]})}
                for k_, (op_, _n, _k) in _ann.items():
                    payload[f"objpos_{k_}"] = op_
                for k, (fr, wr, st, ac, _) in eps.items():
                    payload[f"front_{k}"] = np.asarray(fr, dtype=object)
                    payload[f"wrist_{k}"] = np.asarray(wr, dtype=object)
                    payload[f"state_{k}"] = np.asarray(st, np.float32)
                    payload[f"action_{k}"] = np.asarray(ac, np.float32)
                np.savez_compressed(out / out_name, **payload)
            tot_try += n_try; tot_ok += n_ok; tot_col += n_col
            print(f"[{pi}/{len(plan)}] {cat[:8]} s={s:.1f} {tid[:48]} ok {n_ok}/{n_try} 衝突 {n_col} "
                  f"累計 {tot_ok}/{tot_try} {(time.time()-t0)/60:.0f}分", flush=True)
        env.close()
        if ol is not None:
            ol[1].close()
    print(f"=== REPLAY_FAST_DONE 採用 {tot_ok}/{tot_try}(衝突 {tot_col}) → {out} ===", flush=True)


if __name__ == "__main__":
    main()
