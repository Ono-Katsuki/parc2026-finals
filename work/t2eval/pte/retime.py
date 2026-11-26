#!/usr/bin/env python
"""★ 11/17 短く・まっすぐ・滑らかな先生(T1/T2 の滑らかさの係数用)。記録 records/2026-10-30/r3x.md「11/17 午後」。
成功した軌跡(state_0 = 手先の位置 3 + quat 4 + 指 2、action_0)から、指の開閉の前後(接触の区間)はそのまま残し、
あいだの移動だけを 折れ線に簡略化(RDP)→ 最短の回転 → 1 山の加減速(min-jerk、頂点の速さに上限)で作り直す。
出力は collect_dpo の PARC_REPLAY 用(json の 3 つ目に "track" を付けて、作り直した手先の列へ寄せながら再生する)。
成否・衝突・300 step は再生で確かめ、通ったものだけが手本(通らなければ元の手本のまま)。

usage: retime.py <名前> <成功した npz の dir> [--limit N] [--eps 0.015] [--vmax 0.0095] [--wmax 0.06] [--pre 12] [--post 8]
出力: work/t2eval/pte/rt/<名前>/src/*.npz(meta・state_0・action_0)・<名前>.json・<名前>.txt・要約
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.ndimage import gaussian_filter1d

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("src")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--eps", type=float, default=0.03)     # 折れ線の簡略化の許容(m)
ap.add_argument("--vmax", type=float, default=0.011)    # 巡航の速さ(m/step)。π の中央 0.8〜1.1cm・腕の上限 1.3cm
ap.add_argument("--ramp", type=int, default=6)          # 加速・減速の step
ap.add_argument("--stride", type=int, default=1)        # 入力を何本おきに使うか(試作で課題を散らす)
ap.add_argument("--wmax", type=float, default=0.06)     # 回転の頂点の速さ(rad/step)
ap.add_argument("--pre", type=int, default=12)          # 指の切り替えの前に残す step
ap.add_argument("--post", type=int, default=8)          # 後に残す step
ap.add_argument("--round", type=float, default=4.0)     # 折れ線の角を丸める σ(step)
ap.add_argument("--offset", type=int, default=0)        # 分割して並べるときの開始位置
ap.add_argument("--keepact", type=int, default=1)      # 残した区間は元の行動を使う
ap.add_argument("--seam", type=int, default=1)         # ★ 11/17 夜 継ぎ目の速さ・向き合わせ(0 で従来)
ap.add_argument("--contact", type=float, default=0.0)  # ★ 11/20 夜 接触で動かす区間(引き出しを引く・皿を押す・つまみを回す)も残す。元の手本で「指令の向きへ実際に進んだ量 / 指令」が自由な移動のこの倍率未満の区間(0 で従来 = 指の切り替えの前後だけ残す)
ap.add_argument("--cwin", type=int, default=6)         # その比を取る窓(step)
ap.add_argument("--cmin", type=int, default=8)         # 接触とみなす最短の長さ(step)。加速の遅れ(数 step)を拾わない
ap.add_argument("--cpad", type=int, default=5)         # 接触の区間の前後に足して残す step
ap.add_argument("--out", default="work/t2eval/pte/rt")
a = ap.parse_args()


def rdp(P, eps):
    """折れ線の簡略化。残す点の添字を返す"""
    keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True
    st = [(0, len(P) - 1)]
    while st:
        i, j = st.pop()
        if j <= i + 1:
            continue
        d = P[j] - P[i]; L = np.linalg.norm(d)
        v = P[i + 1:j] - P[i]
        dist = np.linalg.norm(v, axis=1) if L < 1e-9 else np.linalg.norm(np.cross(v, d / L), axis=1)
        k = int(dist.argmax())
        if dist[k] > eps:
            k += i + 1; keep[k] = True; st += [(i, k), (k, j)]
    return np.flatnonzero(keep)


def profile(n, a0=0.0, a1=0.0):
    """0→1 の進み方(n+1 点)。なめらかに加速 → 一定 → なめらかに減速(1 山)。
    ★ 11/17 夜 継ぎ目の速さ合わせ: 両端は 0 でなく、残した区間の速さ(巡航に対する比 a0・a1)から始めて終える"""
    r = max(1, min(a.ramp, n // 3))
    v = np.ones(n)
    u = (np.arange(r) + 0.5) / r; ss = 3 * u**2 - 2 * u**3
    v[:r] = a0 + (1 - a0) * ss; v[n - r:] = a1 + (1 - a1) * ss[::-1]
    s = np.concatenate([[0], np.cumsum(v)])
    return s / s[-1]


def retime_seg(P, Q, Ppre=None, Ppost=None):
    """1 つの移動区間(両端を含む n+1 点)を作り直す。返り値は新しい (P, Q)(両端は元と同じ)。短くならなければ None"""
    n = len(P) - 1
    idx = rdp(P, a.eps); V = P[idx]
    seg = np.linalg.norm(np.diff(V, axis=0), axis=1); L = float(seg.sum())
    r0, r1 = R.from_quat(Q[0]), R.from_quat(Q[-1])
    ang = float((r1 * r0.inv()).magnitude())
    T = int(np.ceil(max(L / a.vmax + a.ramp, ang / a.wmax + a.ramp, 4)))
    T = min(T, n)                       # 長くはしない(同じ長さなら経路と回転だけ直す)
    vin = float(np.linalg.norm(Ppre[-1] - Ppre[-2])) if (a.seam and Ppre is not None and len(Ppre) > 1) else 0.0
    vout = float(np.linalg.norm(Ppost[1] - Ppost[0])) if (a.seam and Ppost is not None and len(Ppost) > 1) else 0.0
    vc = max(L / max(T, 1), 1e-6)
    s = profile(T, min(1.0, vin / vc), min(1.0, vout / vc))
    cum = np.concatenate([[0], np.cumsum(seg)])
    if L < 1e-6:
        Pn = np.repeat(P[:1], T + 1, 0)
    else:
        Pn = np.stack([np.interp(s * L, cum, V[:, k]) for k in range(3)], 1)
        if a.round > 0 and T > 6:
            if a.seam and Ppre is not None and Ppost is not None and len(Ppre) > 1 and len(Ppost) > 1:
                # 継ぎ目の向き合わせ: 残した区間の点を前後につないでから丸める(向きが継ぎ目で折れない)
                Ps = gaussian_filter1d(np.concatenate([Ppre[:-1], Pn, Ppost[1:]]), a.round, axis=0, mode="nearest")[len(Ppre) - 1:len(Ppre) - 1 + T + 1]
            else:
                Ps = gaussian_filter1d(Pn, a.round, axis=0, mode="nearest")
            w = np.minimum(np.arange(T + 1), np.arange(T + 1)[::-1]) / max(1.0, 3 * a.round)   # 両端は元の点に固定
            w = np.clip(w, 0, 1)[:, None]
            Pn = w * Ps + (1 - w) * Pn
    Qn = Slerp([0, 1], R.concatenate([r0, r1]))(s).as_quat() if ang > 1e-6 else np.repeat(Q[:1], T + 1, 0)
    return Pn, Qn


def gains(P, Q, A):
    """元の軌跡から「行動 1 あたり実際に動く量」を見積もる(先回りの行動を作るため)"""
    dp = np.diff(P, axis=0); ap_ = A[:-1, :3]
    m = np.abs(ap_) > 0.05
    gp = float(np.median((dp[m] / ap_[m]))) if m.sum() > 20 else 0.012
    rq = R.from_quat(Q); dr = (rq[1:] * rq[:-1].inv()).as_rotvec(); ar = A[:-1, 3:6]
    m = np.abs(ar) > 0.05
    gr = float(np.median((dr[m] / ar[m]))) if m.sum() > 20 else 0.1
    return float(np.clip(gp, 0.006, 0.03)), float(np.clip(gr, 0.03, 0.4))


def one(f):
    z = np.load(f, allow_pickle=True)
    m = json.loads(str(z["meta"])); e = m["episodes"][0] if isinstance(m["episodes"], list) else m["episodes"]
    if not (e.get("success") and not e.get("collided")):
        return None
    S = np.asarray(z["state_0"], np.float64); A = np.asarray(z["action_0"], np.float64)
    P, Q = S[:, :3], S[:, 3:7]
    Q = Q.copy()
    for i in range(1, len(Q)):          # quat の符号をそろえる
        if np.dot(Q[i], Q[i - 1]) < 0:
            Q[i] = -Q[i]
    g = np.sign(A[:, 6]); g[g == 0] = -1
    ev = [i for i in range(1, len(g)) if g[i] != g[i - 1]]
    keep = np.zeros(len(P), bool)       # そのまま残す step(接触の区間)
    for i in ev:
        keep[max(0, i - a.pre):min(len(P), i + a.post + 1)] = True
    keep[-1] = True; keep[0] = True
    nck = 0
    if a.contact > 0 and len(P) > 2 * a.cwin:
        dp = np.diff(P, axis=0); cmd = A[:len(dp), :3]; nc = np.linalg.norm(cmd, axis=1)
        al = (dp * cmd).sum(1) / np.maximum(nc, 1e-6)                      # 指令の向きへ進んだ量(m)
        W = np.ones(a.cwin); c = np.convolve(nc, W, "same"); r = np.convolve(al, W, "same") / np.maximum(c, 1e-6)
        ok = c > 0.15 * a.cwin                                             # 腕を動かそうとしている step だけ(止めて待つ区間は対象外)
        if ok.sum() > 10:
            ref = float(np.percentile(r[ok], 75))                          # 自由な移動の「行動 1 あたりの進み」
            ct = ok & (r < a.contact * ref); t = 0
            while t < len(ct):
                if not ct[t]: t += 1; continue
                u = t
                while u < len(ct) and ct[u]: u += 1
                if u - t >= a.cmin:
                    lo, hi = max(0, t - a.cpad), min(len(P), u + a.cpad + 1); nck += int((~keep[lo:hi]).sum()); keep[lo:hi] = True
                t = u
    gp, gr = gains(P, Q, A)
    outP, outQ, outG, kind = [P[0]], [Q[0]], [g[0]], [0]; sidx = [0]   # sidx = 元の step(作り直した点は -1)
    i = 0; n_re = 0
    while i < len(P) - 1:
        if keep[i] and keep[i + 1]:
            outP.append(P[i + 1]); outQ.append(Q[i + 1]); outG.append(g[i + 1]); kind.append(0); sidx.append(i + 1); i += 1; continue
        j = i + 1
        while j < len(P) - 1 and not keep[j]:
            j += 1
        c = int(3 * a.round) + 1
        r = retime_seg(P[i:j + 1], Q[i:j + 1], P[max(0, i - c):i + 1], P[j:j + c + 1])
        if r is None:
            for k in range(i + 1, j + 1):
                outP.append(P[k]); outQ.append(Q[k]); outG.append(g[k]); kind.append(0); sidx.append(k)
        else:
            Pn, Qn = r; n_re += 1
            for k in range(1, len(Pn)):
                outP.append(Pn[k]); outQ.append(Qn[k]); outG.append(g[i]); kind.append(1); sidx.append(-1)
            outG[-1] = g[j]; sidx[-1] = j
        i = j
    Pn, Qn, G = np.asarray(outP), np.asarray(outQ), np.asarray(outG)
    rq = R.from_quat(Qn)
    An = np.zeros((len(Pn), 7), np.float32)
    An[:-1, :3] = np.clip(np.diff(Pn, axis=0) / gp, -1, 1)
    An[:-1, 3:6] = np.clip((rq[1:] * rq[:-1].inv()).as_rotvec() / gr, -1, 1)
    An[:, 6] = G
    if a.keepact:                       # ★ 11/17 夜 残した区間は元の行動そのまま(状態から逆算した行動は 2cm ずれ、そのまま再生でも 24/138 しか通らなかった)
        for t in range(len(Pn) - 1):
            if sidx[t] >= 0 and sidx[t + 1] == sidx[t] + 1 and sidx[t] < len(A):
                An[t] = A[sidx[t]]
        if sidx[-1] >= 0 and sidx[-1] < len(A): An[-1] = A[sidx[-1]]
    Sn = np.zeros((len(Pn), S.shape[1]), np.float32); Sn[:, :3] = Pn; Sn[:, 3:7] = Qn
    return m, Sn, An, dict(n0=len(P), n1=len(Pn), seg=n_re, ev=len(ev), gp=gp, gr=gr, ck=nck,
                           path0=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()),
                           path1=float(np.linalg.norm(np.diff(Pn, axis=0), axis=1).sum()))


def main():
    out = Path(a.out) / a.name; (out / "src").mkdir(parents=True, exist_ok=True)
    fs = sorted(glob.glob(a.src + "/*.npz"))[a.offset::a.stride]
    rep, rows = {}, []
    for f in fs:
        try:
            r = one(f)
        except Exception as ex:
            print("★", os.path.basename(f)[:60], type(ex).__name__, str(ex)[:80]); continue
        if r is None:
            continue
        m, Sn, An, st = r
        tid = m["task_id"]; o = out / "src" / os.path.basename(f)
        np.savez_compressed(o, meta=json.dumps({"task_id": tid, "retime_of": os.path.basename(f), **st}), state_0=Sn, action_0=An)
        rep[tid] = [str(o.resolve()), 0, "track"]; rows.append(st)
        if a.limit and len(rep) >= a.limit:
            break
    (out / f"{a.name}.json").write_text(json.dumps(rep)); (out / f"{a.name}.txt").write_text("\n".join(rep) + "\n")
    if rows:
        med = lambda k: float(np.median([r[k] for r in rows]))
        print(f"作り直し {len(rows)} 本: step {med('n0'):.0f} → {med('n1'):.0f}・経路 {med('path0'):.2f} → {med('path1'):.2f} m・"
              f"区間 {med('seg'):.0f}・行動 1 あたり 位置 {med('gp')*100:.2f}cm 回転 {med('gr'):.3f}rad"
              + (f"・接触で残した step 中央 {med('ck'):.0f}(1 つでも残した本 {sum(r['ck'] > 0 for r in rows)})" if a.contact > 0 else ""))
    print("RETIME_DONE", out)


if __name__ == "__main__":
    sys.exit(main())
