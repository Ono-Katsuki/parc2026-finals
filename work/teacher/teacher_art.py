#!/usr/bin/env python
"""★ 10/28 R3 T3 の関節の課題(work/gen_t3_art.py → work/t3_grid_art: 引き出しの開閉・電子レンジの扉・コンロ)の先生。
teacher_x は「掴んで置く以外の目標」で打ち切るので、格子の関節 40 マスは手本 0 本だった(records/2026-10-28/t3_grid_coverage.md)。

  * 動き: 同じ動作(開ける/閉める/つける/消す)をした人手デモ(work/teacher/hphase_l90・hphase)の関節の区間を借りる。
    手先の軌道を「動かす部位の座標」で表し、いまの場面の同じ部位の座標へ写して閉ループで追う(teacher_v1 の関節の区間と同じ:
    pre_start で接触の手前から、transit_smooth で始点へ、track_ff で人手の行動を土台に追う)。
    部位の座標 = 引き出しは段の領域の site(引き出しと一緒に動く。10/28 実測: 開けると 0.14〜0.16m 動く)、電子レンジ・コンロは本体。
    段の違い・白/木の棚の違いも site の座標で吸収する(棚の向きは場面で 180° 違うが site の姿勢で回す)。
    候補の順: 同じ型・同じ段 > 同じ型・別の段 > 別の型の棚・同じ段 > 別の型・別の段。関節の値は棚の 3 次元 = 上・中・下(10/28 実測)。
  * 初期状態: 逆向きの種の人手デモの終わりの状態(順方向の終わり = この課題の始まり。例: KS7 開ける → 閉める課題)。
    ★ ロボットはホームへ戻す(公式 T3 の pruned_init は 4 課題 × 50 本ともロボットの関節がホームで分散 0、10/28 実測。
    R3 の A/E も make_init_grid・make_init_synth の init = ホームから)。逆向きの種が無い課題は bddl のサンプル(init 述語どおり)。
    検証は make_init_grid と同じ公式の注入手順(reset → 注入 → 10 step → 40 step で対象外の物 1mm 以内・目標が立たない)。
    作った init は --init-dir に <課題>.pruned_init で残す(次からはそれを読む)。
  * 判定は teacher_x と同じ: 目標の述語 ∧ 対象外の物 1mm 以内 ∧ 300 step 以内 ∧ 最後は指を開いて離れる ∧ |z| 上限。出力の形も同じ。
  ./venv/bin/python work/teacher/teacher_art.py --only C_KITCHEN_SCENE7 --inits 2 --out /tmp/tart_smoke
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_x as TX  # noqa: E402  make_env / make_vis_env / end_states / HP_DIRS / MAXS / _MU / _SD / FIN
import teacher_v1 as T1  # noqa: E402  pre_start / human_traj
from tv1_common import R, goal_states, pred_status, joint_states, anchor_pose, nonint_p0, Snap  # noqa: E402
from tv1_phases import load as load_h, runs  # noqa: E402
from tv1_track import track_ff, transit_smooth, to_world, full_R, rate_limit, RATE_TR0, RATE_RO0  # noqa: E402
from rh_official import Rec  # noqa: E402

MAXS = TX.MAXS
DRAWER = re.compile(r"^(\w+_cabinet_\d+)_(top|middle|bottom)_region$")
LEVEL_DIM = {"top": 0, "middle": 1, "bottom": 2}   # 棚の関節 3 次元の並び(10/28 実測: KS1 上/下・goal 中・KS5 上・KS4 下)
CANON = {"open": "Open", "close": "Close", "turnon": "Turnon", "turnoff": "Turnoff"}
OPP = {"Open": "Close", "Close": "Open", "Turnon": "Turnoff", "Turnoff": "Turnon"}
# 動作ごとの関節の変化の向き(10/28 実測: 引き出しは開けると負、電子レンジも開けると負、コンロはつけると正)
SIGN = {"Open": -1, "Close": +1, "Turnon": +1, "Turnoff": -1}


def fixture_of(part: str) -> str:
    m = DRAWER.match(part)
    return m.group(1) if m else part


def level_of(part: str):
    m = DRAWER.match(part)
    return m.group(2) if m else None


def typ(name: str) -> str:
    return re.sub(r"_\d+$", "", name)


def kind_of(part: str) -> str:
    return "drawer" if level_of(part) else typ(part)


# ---------------------------------------------------------------- 人手の関節の区間
_DONORS = None


def donors():
    """全場面の人手デモから、関節の動作(goal の Open/Close/Turnon/Turnoff)ごとに、その部位の関節が動いた区間を集める。"""
    global _DONORS
    if _DONORS is not None:
        return _DONORS
    out = []
    for d in TX.HP_DIRS:
        if not d.exists():
            continue
        for f in sorted(d.glob("*.npz")):
            m, eps = load_h(f.stem, d)
            goal = [tuple(g) for g in m["goal"]]
            arts = [(CANON[g[0]], g[1]) for g in goal if len(g) == 2 and g[0] in CANON]
            for pred, part in arts:
                fx = fixture_of(part)
                for i, ep in sorted(eps.items()):
                    if not bool(ep.get("done", False)):
                        continue
                    jn = [str(x) for x in ep["jnames"]]; jd = [int(x) for x in ep["jdims"]]
                    if fx not in jn:
                        continue
                    off = sum(jd[:jn.index(fx)]); n = jd[jn.index(fx)]
                    k = LEVEL_DIM.get(level_of(part), 0) if n > 1 else 0
                    v = np.asarray(ep["joints"][:, off + k], np.float64)
                    mov = np.concatenate([[False], np.abs(np.diff(v)) > 1e-3])
                    rr = [r for r in runs(mov) if r[1] - r[0] >= 2]
                    if not rr:
                        continue
                    t0, t1 = rr[0][0], min(rr[-1][1], len(v) - 1)
                    delta = float(v[t1] - v[max(t0 - 1, 0)])
                    if delta * SIGN[pred] < 0.02:     # 向きが逆・動きが小さい区間は使わない
                        continue
                    out.append({"stem": f.stem, "i": i, "ep": ep, "pred": pred, "part": part, "fixture": fx, "ftype": typ(fx),
                                "level": level_of(part), "t0": int(t0), "t1": int(t1), "delta": delta})
    _DONORS = out
    return out


def donor_cands(pred: str, part: str, rot: int = 0):
    """同じ動作・同じ種類(引き出し/電子レンジ/コンロ)の区間を、同じ型・同じ段 > 同じ型・別の段 > 別の型・同じ段 > 別の型・別の段 の順に。
    rot: 先頭の組の中を回す(init ごとに違う人手を先に試して手本の動きを散らす)。"""
    ft, lv, kd = typ(fixture_of(part)), level_of(part), kind_of(part)
    cs = [dn for dn in donors() if dn["pred"] == pred and kind_of(dn["part"]) == kd]

    def grp(dn):
        st, sl = dn["ftype"] == ft, dn["level"] == lv
        return 0 if (st and sl) else 1 if st else 2 if sl else 3
    cs.sort(key=lambda dn: (grp(dn), dn["stem"], dn["i"]))
    g0 = [dn for dn in cs if grp(dn) == 0]
    if g0 and rot:
        r = rot % len(g0); g0 = g0[r:] + g0[:r]
        cs = g0 + [dn for dn in cs if grp(dn) != 0]
    return cs


# ---------------------------------------------------------------- 初期状態
def robot_idx(env):
    rob = env.robots[0]
    return (list(rob._ref_joint_pos_indexes), list(rob._ref_joint_vel_indexes),
            list(rob._ref_gripper_joint_pos_indexes), list(rob._ref_gripper_joint_vel_indexes))


def verify_init(env, st, gs, start_pred, part, interest, settle=40):
    """公式の注入手順で検証(make_init_grid と同じ): reset → 注入 → 10 step(基準)→ 40 step。戻り値 None(良い)か理由。"""
    dim = env.robots[0].action_dim
    env.reset(); env.sim.set_state_from_flattened(st); env.sim.forward()
    obs = None
    for _ in range(10):
        obs, _, done, _ = env.step(np.zeros(dim))
    # ★ 開ける/つける課題の始まり(閉/消)は述語の閾値が厳密(棚の閉 = qpos > 0.0、コンロの消 = qpos < 0.0)で、LIBERO の既定 0.0 は
    #   「閉」にならない(10/28 実測: 開ける課題の init が全部「始まりの状態でない」で 0 本)。種(KS1 開ける)の init も 0.0 → 目標が立たないことだけ見る
    strict = start_pred in ("Open", "Turnon")
    if strict and not all(pred_status(env, [(start_pred.lower(), part)])):
        return "始まりの状態でない"
    base = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
            if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos")}
    for _ in range(settle):
        obs, _, done, _ = env.step(np.zeros(dim))
    if done or all(pred_status(env, gs)):
        return "最初から達成"
    for n, p0 in base.items():
        c = obs.get(n + "_pos")
        if c is not None and n not in interest and float(np.linalg.norm(np.asarray(c) - p0)) > 0.001:
            return f"静止で {n} が動く"
    if strict and not all(pred_status(env, [(start_pred.lower(), part)])):
        return "始まりの状態が崩れる"
    return None


def build_inits(env, name, mt, n, seed, interest, log_fn):
    """逆向きの種の終わりの状態(ロボットはホーム)→ 足りなければ bddl のサンプル。検証を通ったものを n 本まで。"""
    art = mt["art"]; part, start = art["part"], art["start"]
    gs = goal_states(env); dim = env.robots[0].action_dim
    qp, qv, gp, gv = robot_idx(env)
    keep, why = [], Counter()
    h = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    ends = TX.end_states(art["init_seed"]) if art.get("init_seed") else []
    order = list(range(len(ends)))
    random.Random(seed * 7919 + h).shuffle(order)
    for k in order:
        if len(keep) >= n:
            break
        env.reset(); sim = env.sim
        hq, hg = sim.data.qpos[qp].copy(), sim.data.qpos[gp].copy()
        try:
            sim.set_state_from_flattened(ends[k]); sim.forward()
        except ValueError:
            why["次元"] += 1; continue
        sim.data.qpos[qp] = hq; sim.data.qvel[qv] = 0; sim.data.qpos[gp] = hg; sim.data.qvel[gv] = 0; sim.forward()
        for _ in range(10):
            env.step(np.zeros(dim))
        st = np.asarray(sim.get_state().flatten(), np.float64).copy()
        bad = verify_init(env, st, gs, start, part, interest)
        if bad:
            why["終わりの状態: " + bad] += 1; continue
        keep.append(st)
    for tr in range(30):
        if len(keep) >= n:
            break
        env.seed(seed * 100_000 + (h % 9973) * 10 + tr)
        try:
            env.reset()
        except Exception:
            why["reset"] += 1; continue
        for _ in range(10):
            env.step(np.zeros(dim))
        st = np.asarray(env.sim.get_state().flatten(), np.float64).copy()
        bad = verify_init(env, st, gs, start, part, interest)
        if bad:
            why["サンプル: " + bad] += 1; continue
        keep.append(st)
    log_fn(f"  init {len(keep)}/{n}(終わりの状態 {len(ends)} 本から、却下 {dict(why)})")
    return keep


# ---------------------------------------------------------------- 本体
def run_art(env, obs, dim, gs, interest, part, cands, max_cand, zcap=5.0):
    """関節の部位 part を、人手の区間を写して動かす。戻り値 (成功, rec, 理由, 記録)。
    候補(人手の区間)ごとに、始点への移動を 2 通り試す: top = 上がって真上から降りる(teacher_v1 と同じ)、
    front = 人手が近づいた向きの手前 FRONT m(始点と同じ高さ)まで行ってから水平に寄る。
    ★ 10/28 front を足した理由: 上の引き出しが開いている場面(KS10・KS5)で中/下の引き出しへ真上から降りると開いた引き出しに当たり
    「始点に届かない」が 8 候補とも続いた。移動で失敗したときだけ front を試す(区間の追い方は同じ)。"""
    p0 = nonint_p0(obs, interest); dmax = {}

    def watch(o):
        for kk, v in p0.items():
            c = o.get(kk + "_pos")
            if c is not None:
                dd = float(np.sum(np.abs(np.asarray(c) - v)))
                if dd > dmax.get(kk, 0.0):
                    dmax[kk] = dd

    def collided():
        return any(v > 0.001 for v in dmax.values())

    def hit():
        return max(dmax, key=dmax.get) if dmax else "?"
    tgt_anc = part if level_of(part) else fixture_of(part)
    snap = Snap(env, obs)
    why, log, rec, tried = "候補なし", [], Rec(record=True), []
    front_d = float(os.environ.get("TART_FRONT", "0.15"))
    for dn in cands[:max_cand]:
        ep = dn["ep"]; T_ = len(ep["eef"])
        ts = T1.pre_start(ep, dn["t0"]); te = min(T_ - 1, dn["t1"] + 15)
        src_anc = dn["part"] if dn["level"] else dn["fixture"]
        ht = T1.human_traj({"ep": ep}, src_anc, False, ts, te, None)
        if ht is None:
            why = f"基準 {src_anc} が無い"; tried.append(why); continue
        Pr, Rr, gcmd, _, hact, aR_h = ht
        reached = False
        for mode in ("top", "front"):
            obs = snap.restore(); dmax.clear(); rec = Rec(record=True)
            cur_a = anchor_pose(env, tgt_anc)
            if cur_a is None:
                why = f"基準 {tgt_anc} が無い"; tried.append(why); break
            aR = full_R(cur_a[3:])
            Pw, Rw = to_world(Pr, Rr, cur_a[:3], aR)
            eef_z = float(np.asarray(obs["robot0_eef_pos"])[2])
            if mode == "top":
                clear = max(float(Pw[0][2]), eef_z) + float(os.environ.get("TX_CLEAR", "0.06"))
                okt, obs, _, _ = transit_smooth(env, obs, rec, Pw[0], Rw[0], watch, dim, clear, -1.0, max_steps=150)
            else:
                kc = min(len(Pw) - 1, max(dn["t0"] - ts, 0))
                u = np.asarray(Pw[0], np.float64) - np.asarray(Pw[kc], np.float64); u[2] = 0.0; nu = float(np.linalg.norm(u))
                if nu < 0.02:
                    why = "前から寄れない"; tried.append(why); break
                W = np.asarray(Pw[0], np.float64) + u / nu * front_d
                okt, obs, _, _ = transit_smooth(env, obs, rec, W, Rw[0], watch, dim, max(float(W[2]), eef_z) + 0.02, -1.0, max_steps=150)
                if okt and not collided():
                    okt, obs, _, _ = transit_smooth(env, obs, rec, Pw[0], Rw[0], watch, dim, float(Pw[0][2]), -1.0, max_steps=80)
            if collided():
                why = f"移動で接触({hit()})"; tried.append(why); continue
            # ★ 始点に届かない候補は捨てる(10/28 KS7 の電子レンジ: 扉が奥へ開き、KS6 の人手の押す点が台座から 0.93m = 腕の外。
            #   届かないまま押し続けた行動列は手本にしない)
            rem = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], np.float64) - np.asarray(Pw[0], np.float64)))
            if not okt and rem > 0.03:
                why = "始点に届かない"; tried.append(why); continue
            reached = True; break    # 始点に着いた → この寄り方で区間を追う
        if not reached:
            continue  # top も front も始点に着かない → 次の候補
        okk, obs, _, _ = track_ff(env, obs, rec, Pw, Rw, gcmd, hact, aR @ aR_h.T, watch, dim, label=f"joint:{part}", speed=1.0)
        if collided():
            why = f"区間で接触({hit()})"; tried.append(why); continue
        if len(rec.acts) > MAXS:
            why = "時間切れ"; tried.append(why); continue
        pre = all(pred_status(env, gs))
        # ★ 目標の閾値は人手の到達点のすぐ手前(引き出し 開 < −0.14・人手 −0.142〜−0.16、電子レンジ 開 < −1.3・人手 −1.33、コンロ 点 ≥ 0.5・人手 0.513)。
        #   写した軌道では少し足りないことがあるので、関節が動いていた最後の 8 step の手先の向きにそのまま押し/引きを続ける(最大 EXT step、述語が立てば止める)
        n_ext = 0
        if not pre:
            k1 = min(len(Pw) - 1, max(dn["t1"] - ts, 1)); k0 = max(dn["t0"] - ts, 0, k1 - 8)
            dv = np.asarray(Pw[k1], np.float64) - np.asarray(Pw[k0], np.float64); nv = float(np.linalg.norm(dv))
            if nv > 1e-4:
                mag = float(np.clip(np.mean(np.linalg.norm(hact[k0:k1 + 1, :3], axis=1)), 0.15, 0.5))
                for _ in range(int(os.environ.get("TART_EXT", "20"))):
                    a = np.zeros(dim, np.float32); a[:3] = dv / nv * mag; a[6] = float(gcmd[k1])
                    a = rate_limit(a, rec.acts[-1] if rec.acts else None, RATE_TR0 * 2, RATE_RO0)
                    rec.push(obs, a, "extend"); obs, _, _, _ = env.step(a); watch(obs); n_ext += 1
                    if all(pred_status(env, gs)) or collided():
                        break
            pre = all(pred_status(env, gs))
            if collided():
                why = f"延長で接触({hit()})"; tried.append(why); continue
        # ★ 指を開いて部位から離れるまでを手本にする(teacher_x の「離す」と同じ)。
        #   10/28: 開いた指のまま部位の反対側へ引くと取っ手に掛かって閉めた引き出しが戻った(KS4 下の引き出し「離すと戻る」×3)
        #   → 開く 4 step → 真上へ 4 step(取っ手から外す)→ 部位の反対側へ少し上がりながら 6 step
        ca = anchor_pose(env, tgt_anc)
        away = np.asarray(obs["robot0_eef_pos"], np.float64)[:2] - (ca[:2] if ca is not None else 0.0)
        nrm = float(np.linalg.norm(away)); away = away / nrm if nrm > 1e-6 else np.zeros(2)
        for k_ in range(14):
            a = np.zeros(dim, np.float32); a[6] = -1.0
            if 4 <= k_ < 8:
                a[2] = 0.25
            elif k_ >= 8:
                a[0], a[1], a[2] = 0.3 * away[0], 0.3 * away[1], 0.1
            a = rate_limit(a, rec.acts[-1] if rec.acts else None, RATE_TR0, RATE_RO0)
            rec.push(obs, a, "release"); obs, _, _, _ = env.step(a); watch(obs)
        done = all(pred_status(env, gs))
        for _ in range(6):
            if done:
                break
            a = np.zeros(dim, np.float32); a[2] = 0.2; a[6] = -1.0
            a = rate_limit(a, rec.acts[-1] if rec.acts else None, RATE_TR0, RATE_RO0)
            rec.push(obs, a, "settle"); obs, _, _, _ = env.step(a); watch(obs)
            done = all(pred_status(env, gs))
        if collided():
            why = f"最後に接触({hit()})"; tried.append(why); continue
        if not done:
            why = "離すと戻る" if pre else "未達"; tried.append(why); continue
        if len(rec.acts) > MAXS:
            why = "時間切れ"; tried.append(why); continue
        ta_ = np.stack(rec.acts).astype(np.float64)
        z_ = float(np.abs((ta_[:, :6] - TX._MU) / TX._SD).max()) if len(ta_) >= 12 else 0.0
        if z_ > zcap:   # 門は緩めない(teacher_x と同じ 5.0)。次の候補へ
            why = "|z| 上限超え"; tried.append(why); continue
        log.append(f"{part}: 人手 {dn['stem'][-40:]}#{dn['i']}({dn['ftype']}・{dn['level'] or '-'}・{mode})" + (f" 延長 {n_ext}" if n_ext else ""))
        return True, rec, "", log
    if tried:
        c_ = Counter(tried); why = " / ".join(f"{k}×{v}" for k, v in c_.most_common(3))
    return False, rec, why, log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(R / "work/t3_grid_art"), help="課題の bddl と BENCH.json のディレクトリ")
    ap.add_argument("--mech", default="C", help="作る機構(頭文字、| 区切り)")
    ap.add_argument("--only", default="", help="課題名の部分一致(| 区切り)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inits", type=int, default=3)
    ap.add_argument("--max-cand", type=int, default=8)
    ap.add_argument("--zcap", type=float, default=5.0)
    ap.add_argument("--out", default=str(R / "work/pool_t3art1028"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-dir", default=str(R / "work/t3_grid_art_init"), help="作った init の置き場(<課題>.pruned_init)。あれば読む")
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--vis-force", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path.insert(0, str(TX.FIN))
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    sys.path.remove(str(TX.FIN))
    import torch
    meta_all = json.loads((Path(a.tasks) / "BENCH.json").read_text())
    mechs = set(a.mech.split("|"))
    names = [n for n in sorted(meta_all) if n[0] in mechs and (Path(a.tasks) / f"{n}.bddl").exists()]
    if a.only:
        names = [n for n in names if any(k in n for k in a.only.split("|"))]
    si, sn = (int(v) for v in a.shard.split("/")); names = [n for i, n in enumerate(names) if i % sn == si]
    if a.limit:
        names = names[: a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    idir = Path(a.init_dir); idir.mkdir(parents=True, exist_ok=True)
    print(f"課題 {len(names)}(人手の関節の区間 {len(donors())})", flush=True)
    rng = random.Random(a.seed); stats = Counter(); t_start = time.time(); results = []
    for k, name in enumerate(names, 1):
        mt = meta_all[name]; art = mt["art"]; part = art["part"]
        bddl = Path(a.tasks) / f"{name}.bddl"
        interest = {art["fixture"]}
        try:
            env = TX.make_env(bddl)
        except Exception as e:
            print(f"[{k}] {name[:60]} 環境を作れない {type(e).__name__} {str(e)[:80]}", flush=True); stats["環境"] += 1; continue
        gs = goal_states(env)
        f_init = idir / f"{name}.pruned_init"
        inits = [np.asarray(x, np.float64) for x in torch.load(f_init, weights_only=False)] if f_init.exists() else []
        if len(inits) < a.inits:
            inits = build_inits(env, name, mt, a.inits, a.seed, interest, lambda s: print(f"[{k}] {name[:56]}{s}", flush=True))
            if inits:
                torch.save(np.stack(inits), f_init)
        if not inits:
            print(f"[{k}] {name[:60]} 初期配置が無い", flush=True); stats["初期配置"] += 1; env.close(); continue
        n_try = min(a.inits, len(inits))
        for j in range(n_try):
            vtag = ""
            if a.vis:
                try:
                    env.close(); env, vtag = TX.make_vis_env(bddl, rng, j, force=a.vis_force); gs = goal_states(env)
                    for _rb in range(int(os.environ.get("TX_BLACK_REDRAW", "0"))):
                        if float(np.asarray(env.reset()["agentview_image"]).mean()) >= 3:
                            break
                        stats["真っ黒の変種を引き直し"] += 1
                        env.close(); env, vtag = TX.make_vis_env(bddl, rng, j, force=a.vis_force); gs = goal_states(env)
                except Exception as e:
                    print(f"[{k}] {name[:60]} 変種の環境を作れない {type(e).__name__} {str(e)[:80]}", flush=True); stats["変種の環境"] += 1
                    env = TX.make_env(bddl); gs = goal_states(env); continue
            env.reset()
            try:
                env.sim.set_state_from_flattened(inits[j]); env.sim.forward()
            except ValueError:
                print(f"[{k}] {name[:60]} 状態の次元が合わない", flush=True); stats["次元"] += 1; break
            dim = env.robots[0].action_dim
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(dim))
            if all(pred_status(env, gs)):
                stats["最初から達成"] += 1; continue
            cands = donor_cands(art["kind"], part, rot=j + a.seed)
            ok, rec, why, log = run_art(env, obs, dim, gs, interest, part, cands, a.max_cand, a.zcap)
            ta = np.stack(rec.acts).astype(np.float32) if rec.acts else np.zeros((0, 7), np.float32)
            if ok and a.vis and rec.front:
                import io as _io
                from PIL import Image as _Im
                if float(np.asarray(_Im.open(_io.BytesIO(rec.front[len(rec.front) // 2]))).mean()) < 3:
                    ok = False; why = "真っ黒(照明の変種)"
            if ok and len(ta) and ta[-1, 6] > 0:
                ok = False; why = "掴んだまま終わる"
            if ok and len(ta) >= 12:
                z = float(np.abs((ta[:, :6].astype(np.float64) - TX._MU) / TX._SD).max())
                if z > a.zcap:
                    ok = False; why = f"|z| {z:.1f} が上限超え"
            stats["成功" if ok else why[:12]] += 1
            results.append({"task": name, "mech": name[0], "init": j, "ok": ok, "why": why, "steps": len(ta), "log": log,
                            "class": art.get("class", ""), "kind": art["kind"], "part": part})
            if ok:
                m = {"task_id": name, "category": f"T3 {mt['mechanism']}", "instruction": mt["language"], "source": mt["source"], "init": j,
                     "jitter": False, "vis": vtag, "teacher": "art", "log": log,
                     "episodes": [{"seed": j, "success": True, "collided": False, "steps": int(len(ta)), "teacher": True}]}
                fr = np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.front), np.uint8)
                wr = np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.wrist), np.uint8)
                np.savez_compressed(out / f"{name}__i{j}.npz", meta=json.dumps(m, ensure_ascii=False), front_0=fr, wrist_0=wr,
                                    state_0=np.stack(rec.states).astype(np.float32), action_0=ta)
            print(f"[{k}/{len(names)}] {name[:56]} init {j} → {'成功' if ok else '失敗'} {len(ta)}step | {why} | {log[-1] if log else ''} | "
                  f"{(time.time()-t_start)/max(1,len(results)):.0f}秒/回", flush=True)
        env.close()
    (out / f"summary_{si}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(f"=== 先生 art: {stats['成功']}/{len(results)} 成功 {dict(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
