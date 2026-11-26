#!/usr/bin/env python3
"""RIS(Robot Initial States)の学習データを人手デモから作る部品(2026-09-30、ユーザーの指示)。

採点の手順(init → 10 step 静止)では、RIS 変種の腕は init で素の姿勢に戻るが、静止中に制御器が腕を
RIS の姿勢(MountedPanda{N}.init_qpos)へ引き、手先が 1〜5cm ずれて残る([[parc2026-ris-erased-by-init-state]])。
replay_fast --ris-approach はこの手順どおりにずれを出した後、
  1. 人手デモの開始姿勢へ滑らかに寄せる(最小躍度の参照点を小さい利得で追う。1 step の行動の変化量を制限し
     servo 短縮版の bang-bang にしない。回転は人手の約 4σ で頭打ち)
  2. 人手デモの行動をそのまま再生する
で 1 本を作る。物体の配置は人手デモの init と同じなので再生が通る。学習済みのモデルは要らない。
★ 09/30 最初の版は腕を Panda{N} の姿勢に手で戻していた(手先 4〜18cm)が、採点の分布(1〜5cm)より大きいので止めた。
"""
import numpy as np

POS_SCALE, ROT_SCALE = 0.05, 0.5   # OSC_POSE の 1 行動単位 = 0.05 m / 0.5 rad(servo_replay と同じ換算)
# ★ 09/30 試走: 回転の行動が人手デモの分布から 5σ 超(人手の回転は sd 0.05〜0.10 と小さい)。回転は成分ごとに人手の約 4σ で頭打ち
ROT_CAP = np.array([0.20, 0.27, 0.38])


def arm_joints(env):
    return [j for j in env.sim.model.joint_names if j.startswith("robot0_joint")]


def eef_pose(env):
    """手先の位置と回転行列(sim から直接。obs を待たない)。"""
    sid = env.robots[0].eef_site_id
    return env.sim.data.site_xpos[sid].copy(), env.sim.data.site_xmat[sid].reshape(3, 3).copy()


def _min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def approach(env, obs, p_goal, R_goal, record, after=None, v_max=0.010, w_max=0.03, k_p=1.0, k_r=1.0,
             a_max=0.8, da_max=0.15, tol_p=0.004, tol_r=0.05, tail=30, n_max=60):
    """現在の手先から (p_goal, R_goal) へ寄せる。record(obs, a) は各 step の前、after(obs) は後に呼ぶ(記録と衝突監視は呼び側)。
    戻り値: (obs, done, 寄せた step 数, 最終の位置誤差 m, 最終の姿勢誤差 rad)。
    - 所要 step は距離/v_max と角度/w_max の大きい方(8〜n_max)。参照点は最小躍度で動かし、着いた後も tail step まで寄せ続ける
    - 行動 = (参照点 − 現在)/0.05·k_p、(参照姿勢·現在ᵀ の回転ベクトル)/0.5·k_r、並進 |a|≤a_max・回転 ≤ ROT_CAP、1 step の変化 ≤ da_max
    - グリッパは開(-1)のまま"""
    from robosuite.utils import transform_utils as T
    dim = env.robots[0].action_dim
    p0, R0 = eef_pose(env)
    dp = p_goal - p0
    r_tot = T.quat2axisangle(T.mat2quat(R_goal @ R0.T))
    ang = float(np.linalg.norm(r_tot))
    n = int(np.clip(max(np.linalg.norm(dp) / v_max, ang / w_max), 8, n_max))
    a_prev = np.zeros(dim, np.float32); a_prev[-1] = -1.0
    done = False; t = 0; ep = er = 0.0
    for t in range(n + tail):
        s = _min_jerk((t + 1) / n)
        p_ref = p0 + dp * s
        R_ref = T.quat2mat(T.axisangle2quat(r_tot * s)) @ R0 if ang > 1e-9 else R0
        p, R = eef_pose(env)
        a = np.zeros(dim, np.float32)
        a[:3] = (p_ref - p) / POS_SCALE * k_p
        a[3:6] = T.quat2axisangle(T.mat2quat(R_ref @ R.T)) / ROT_SCALE * k_r
        a[:3] = np.clip(a[:3], -a_max, a_max)
        a[3:6] = np.clip(a[3:6], -ROT_CAP, ROT_CAP)
        a[:6] = a_prev[:6] + np.clip(a[:6] - a_prev[:6], -da_max, da_max)
        a[-1] = -1.0
        record(obs, a)
        obs, _, done, _ = env.step(a)
        if after is not None:
            after(obs)
        a_prev = a
        p, R = eef_pose(env)
        ep = float(np.linalg.norm(p_goal - p)); er = float(np.linalg.norm(T.quat2axisangle(T.mat2quat(R_goal @ R.T))))
        if done or (t + 1 >= n and ep < tol_p and er < tol_r):
            break
    return obs, done, t + 1, ep, er
