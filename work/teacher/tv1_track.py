"""★ 10/05 先生 v1 の動作の部品。
  track    : 人手の手先の軌道(位置・向き)を、基準の物の座標に合わせて閉ループで追う(replay_fast.servo_replay と同じ制御:
             並進 = 誤差/0.05×gain、回転 = 世界系の誤差 axis-angle/0.5、[-1,1]。目標点は近づいたら進む)。グリッパは人手の指令(閉じる遷移だけ寄せてから)。
  transit  : 自由空間の移動(上がる → 真上へ → 降りる)を合成した軌道で track する。向きは途中で目標へ寄せる。
  push     : お皿などを行き先の向きに押す(行き先の反対側へ回り込み、閉じた指で押す。述語が真で止める)。
すべて rec(rh_official.Rec 互換: push(obs, a, label))に記録し、watch(obs) で非対象物の変位を見る。"""
from __future__ import annotations
import os
import numpy as np
from robosuite.utils import transform_utils as T

_CH_SOFT, _CH_CAP = 0.80, 0.9375


# ★ 10/05 区間のつなぎ目の飛びを消す(v1_full の点検: jerk > 0.3 のチャンクの 9 割が「移動 → 追従」の切れ目、
#   並進 0.44〜0.54・回転 0.09〜0.14 の 1 step の跳び = R1 の成功例の 99.7〜99.9% 点)。1 step の行動の変化をノルムで抑える。
#   区間の入り RAMP step は R1 の 90% 点、それ以外は R1 の 99% 点(区間の内側の人手の動きはほぼ触らない)
RATE_TR0, RATE_RO0, RATE_TR, RATE_RO, RAMP = 0.15, 0.03, 0.30, 0.05, 8
# ★ 10/05 夜 移動区間だけ DART 型のノイズ(ユーザーの指示、文献: MimicGen はノイズを外すと方策が最大 30〜40pt 低下・DART)。
#   実行する行動の並進にだけ σ を足し、記録するラベルは指令のまま(ずれた状態から立て直す手本が増える)。最後の目標から TNOISE_FAR m 以内は足さない
TNOISE = float(os.environ.get("TV1_TNOISE", "0")); TNOISE_FAR = 0.06


def rate_limit(a, prev, d_tr, d_ro):
    """a[:3](並進)・a[3:6](回転)の、直前に実行した行動 prev からの変化をノルムで d_tr・d_ro に抑える。グリッパは触らない。"""
    if prev is None:
        return a
    p_ = np.asarray(prev, np.float64)
    for sl, lim in ((slice(0, 3), d_tr), (slice(3, 6), d_ro)):
        d = np.asarray(a[sl], np.float64) - p_[sl]; n_ = float(np.linalg.norm(d))
        if n_ > lim:
            a[sl] = p_[sl] + d * (lim / n_)
    return a


def _prev(rec):
    return rec.acts[-1] if getattr(rec, "acts", None) else None


def ch_cap(v):
    v = np.asarray(v, np.float32); m = np.abs(v); hi = m > _CH_SOFT
    if np.any(hi):
        v = v.copy(); k = _CH_CAP - _CH_SOFT
        v[hi] = np.sign(v[hi]) * (_CH_SOFT + k * np.tanh((m[hi] - _CH_SOFT) / k))
    return v


def yaw_R(q_xyzw):
    """yaw だけの回転行列(物は立っているので yaw だけ合わせる)。"""
    Rm = T.quat2mat(np.asarray(q_xyzw, np.float64))
    yaw = np.arctan2(Rm[1, 0], Rm[0, 0]); c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def full_R(q_xyzw):
    return T.quat2mat(np.asarray(q_xyzw, np.float64))


def to_rel(P, Q, ap, aR):
    """世界系の手先の列(P: (n,3), Q: (n,4) xyzw)→ 基準の座標。"""
    Pr = (np.asarray(P) - ap) @ aR
    Rr = [aR.T @ T.quat2mat(q) for q in Q]
    return Pr, Rr


def to_world(Pr, Rr, ap, aR):
    return Pr @ aR.T + ap, [aR @ r for r in Rr]


def track_ff(env, obs, rec, P, Rs, grip, ff, Rd, watch, dim, k_fb=1.0, fb_clip=0.30, rot_fb=0.3, rot_clip=0.08,
             tol=0.02, grip_tol=0.010, hold_max=5, max_steps=400, label="track", stop_fn=None, speed=1.0):
    """★ 10/05 人手の行動を土台(フィードフォワード)にして、軌道からのずれだけ弱く直す。
    ゲインで追うだけ(track)だと指令が上限に張り付き(30%)・回転が外れ(|z|>5 が 5.7%)・カクつきが R1 の 11 倍だった。
    ff[k] は人手の行動(世界系)、Rd は基準の向きの差(いまの基準 × 人手の基準^T)で並進・回転を回す。"""
    N = len(P); j = 0.0; hold = 0; n = 0; done = False
    while int(j) < N and n < max_steps:
        k = int(j)
        cur = np.asarray(obs["robot0_eef_pos"], np.float64)
        err = P[k] - cur; dist = float(np.linalg.norm(err))
        Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))
        aa = T.quat2axisangle(T.mat2quat(Rs[k] @ Rc.T))
        a = np.zeros(dim, np.float32)
        f = np.asarray(ff[min(k, len(ff) - 1)], np.float64).copy()
        f[:6] *= speed   # ★ 速めて追うときは人手の行動もその分大きく(目標点を speed ずつ進める)
        fb_t = np.clip(err / 0.05 * k_fb, -fb_clip, fb_clip)
        fb_r = np.clip(aa / 0.5 * rot_fb, -rot_clip, rot_clip)
        a[:3] = ch_cap(Rd @ f[:3] + fb_t)
        a[3:6] = np.clip(Rd @ f[3:6] + fb_r, -1.0, 1.0)
        g_prev = grip[max(k - 1, 0)]
        closing = grip[k] > 0 and g_prev <= 0
        a[6] = g_prev if (closing and dist > grip_tol) else grip[k]
        a = rate_limit(a, _prev(rec), *((RATE_TR0, RATE_RO0) if n < RAMP else (RATE_TR, RATE_RO)))
        rec.prev_tr = a[:3].copy()
        rec.push(obs, a, label)
        obs, _, done, _ = env.step(a)
        n += 1
        if watch is not None:
            watch(obs)
        if done or (stop_fn is not None and stop_fn(obs)):
            return True, obs, n, done
        near = dist < (grip_tol if closing else tol)
        if near or hold >= hold_max:
            nj = j + speed
            for kk in range(k + 1, min(int(nj), N - 1) + 1):   # グリッパの切り替えはまたがない
                if (grip[kk] > 0) != (grip[kk - 1] > 0):
                    nj = float(kk); break
            j = nj; hold = 0
        else:
            hold += 1
    return int(j) >= N, obs, n, done


def transit_smooth(env, obs, rec, tgt_p, tgt_R, watch, dim, clear_z, grip_cmd, vmax=0.85, acc=0.12, tol=0.012,
                   label="transit", max_steps=200, rot_k=0.3, rot_clip=0.08, stop_above=False):
    """★ 10/05 自由空間の移動を滑らかに: 経由点(上がる → 真上 → 目標)へ向けた速度を、最大 vmax・1 step の変化 acc で
    加減速させる(張り付き・カクつきを作らない)。向きは弱い比例で寄せる。
    ★ 10/20 stop_above: 目標の真上の経由点でも減速して止まってから真下へ降りる(角を丸めると斜めに降り、運ぶ物や指が
    目標の隣の物をかすめていた: 電子レンジのマグ・棚の上の丼、teacher_x の「移動で接触」)。既定は従来どおり"""
    cur = np.asarray(obs["robot0_eef_pos"], np.float64)
    z = max(float(clear_z), float(cur[2]))
    if float(np.linalg.norm(np.asarray(tgt_p, np.float64) - cur)) <= 0.08:
        z = float(cur[2])
    wps = []
    if z - cur[2] > 0.01:
        wps.append(np.array([cur[0], cur[1], z]))
    if np.linalg.norm(np.asarray(tgt_p[:2]) - cur[:2]) > 0.01:
        wps.append(np.array([tgt_p[0], tgt_p[1], z]))
    wps.append(np.asarray(tgt_p, np.float64))
    v = np.zeros(3) if rec.prev_tr is None else np.asarray(rec.prev_tr, np.float64).copy()
    wi = 0; n = 0; done = False
    while n < max_steps:
        cur = np.asarray(obs["robot0_eef_pos"], np.float64)
        w = wps[wi]; err = w - cur; d = float(np.linalg.norm(err))
        last = wi == len(wps) - 1
        stop = last or (stop_above and wi == len(wps) - 2)
        if d < (tol if stop else 0.03):
            if last:
                return True, obs, n, done
            wi += 1; continue
        # 目標までの距離で減速(最後の経由点だけ止まる。stop_above なら真上でも止まる)、途中の経由点は角を丸めて抜ける
        speed = min(vmax, (d / 0.05) * 0.5 + 0.08) if stop else vmax
        v_des = err / max(d, 1e-9) * speed
        dv = v_des - v; dn = float(np.linalg.norm(dv))
        if dn > acc:
            dv = dv * (acc / dn)
        v = v + dv
        Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))
        aa = T.quat2axisangle(T.mat2quat(tgt_R @ Rc.T))
        a = np.zeros(dim, np.float32)
        a[:3] = ch_cap(v); a[3:6] = np.clip(aa / 0.5 * rot_k, -rot_clip, rot_clip); a[6] = grip_cmd
        a = rate_limit(a, _prev(rec), *((RATE_TR0, RATE_RO0) if n < RAMP else (RATE_TR, RATE_RO)))
        v = np.asarray(a[:3], np.float64).copy()   # 抑えた分を速度の状態にも反映(次の step の加減速の起点)
        rec.prev_tr = a[:3].copy()
        rec.push(obs, a, label)
        a_ex = a
        if TNOISE > 0 and float(np.linalg.norm(np.asarray(wps[-1], np.float64) - cur)) > TNOISE_FAR:
            a_ex = a.copy(); a_ex[:3] = np.clip(a_ex[:3] + np.random.normal(0.0, TNOISE, 3), -1.0, 1.0)
        obs, _, done, _ = env.step(a_ex)
        n += 1
        if watch is not None:
            watch(obs)
    return False, obs, n, done


def track(env, obs, rec, P, Rs, grip, watch, dim, gain=5.0, tol=0.02, grip_tol=0.010, hold_max=5,
          max_steps=400, label="track", stop_fn=None, rate_limit=0.35, speed=1.0):
    """軌道 (P[k], Rs[k], grip[k]) を追う。戻り値 (最後まで届いたか, obs, step 数, done)。
    speed: 目標点を 1 回に進める数(人手の何倍の速さで追うか)。グリッパの切り替えはまたがない(閉じる点で必ず寄せる)。"""
    N = len(P); j = 0.0; hold = 0; n = 0; done = False
    while int(j) < N and n < max_steps:
        k = int(j)
        cur = np.asarray(obs["robot0_eef_pos"], np.float64)
        err = P[k] - cur; dist = float(np.linalg.norm(err))
        Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))
        aa = T.quat2axisangle(T.mat2quat(Rs[k] @ Rc.T))
        a = np.zeros(dim, np.float32)
        a[:3] = ch_cap(np.clip(err / 0.05 * gain, -1.0, 1.0))
        a[3:6] = np.clip(aa / 0.5, -1.0, 1.0)
        if rate_limit > 0 and rec.prev_tr is not None:
            dv = a[:3] - rec.prev_tr; dn = float(np.linalg.norm(dv))
            if dn > rate_limit:
                a[:3] = rec.prev_tr + dv * (rate_limit / dn)
        rec.prev_tr = a[:3].copy()
        g_prev = grip[max(k - 1, 0)]
        closing = grip[k] > 0 and g_prev <= 0
        a[6] = g_prev if (closing and dist > grip_tol) else grip[k]
        rec.push(obs, a, label)
        obs, _, done, _ = env.step(a)
        n += 1
        if watch is not None:
            watch(obs)
        if done or (stop_fn is not None and stop_fn(obs)):
            return True, obs, n, done
        near = dist < (grip_tol if closing else tol)
        if near or hold >= hold_max:
            nj = j + speed
            for kk in range(k + 1, min(int(nj), N - 1) + 1):   # グリッパの切り替えの手前で止める
                if (grip[kk] > 0) != (grip[kk - 1] > 0):
                    nj = float(kk); break
            j = max(nj, j + 1.0) if nj <= j else nj; hold = 0
        else:
            hold += 1
    return int(j) >= N, obs, n, done


def slerp_list(R0, R1, n):
    from scipy.spatial.transform import Rotation as Rot, Slerp
    key = Rot.from_matrix(np.stack([R0, R1]))
    s = Slerp([0, 1], key)
    return [m for m in s(np.linspace(0, 1, max(n, 2))).as_matrix()]


def path_points(pts, step=0.012):
    """折れ線を step 間隔の点列にする。"""
    out = [np.asarray(pts[0], np.float64)]
    for a, b in zip(pts[:-1], pts[1:]):
        a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out += [a + (b - a) * (i / n) for i in range(1, n + 1)]
    return np.stack(out)


def transit(env, obs, rec, tgt_p, tgt_R, watch, dim, clear_z, grip_cmd, step=0.012, label="transit", max_steps=200, gain=5.0):
    """今の手先 → (真上へ clear_z)→ 目標の真上 → 目標。向きは道のりに沿って目標へ寄せる。"""
    cur = np.asarray(obs["robot0_eef_pos"], np.float64)
    Rc = T.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))
    z = max(float(clear_z), float(cur[2]))
    if float(np.linalg.norm(np.asarray(tgt_p, np.float64) - cur)) <= 0.08:   # 近いときは上がらずにまっすぐ
        z = float(cur[2])
    pts = [cur]
    if z - cur[2] > 0.01:
        pts.append(np.array([cur[0], cur[1], z]))
    if np.linalg.norm(np.asarray(tgt_p[:2]) - cur[:2]) > 0.01:
        pts.append(np.array([tgt_p[0], tgt_p[1], z]))
    pts.append(np.asarray(tgt_p, np.float64))
    P = path_points(pts, step)
    Rs = slerp_list(Rc, tgt_R, len(P))
    grip = np.full(len(P), float(grip_cmd), np.float32)
    return track(env, obs, rec, P, Rs, grip, watch, dim, gain=gain, tol=0.02, hold_max=4, max_steps=max_steps, label=label)
