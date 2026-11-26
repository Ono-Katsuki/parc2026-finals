#!/usr/bin/env python3
"""★ 11/20 作り直した手本(採る本の一覧 take.json = {元の名前: 均した out})を、学習に入れる前に元の本と対で点検する。
   教訓(parc2026-servo-is-bangbang): 新しいデータ源は学習の前に jerk・飽和・|z| を対で見る。
   見る項(同じ式を元と新の両方に当てる。meta の jerk は版で単位が違いうるので使わない):
     ・腕 6 次元の飽和(|a| > 0.9 の step の割合。どれかの次元 / 並進 / 回転)
     ・次元ごとの |z| > 3 の割合(z は元の本を全部合わせた平均・標準偏差で測る)と |a| の平均
     ・行動の 3 階差分 a3・手先の jerk hj・step・経路・回転(両方成功の対の中央と比)
     ・グリッパの切り替えの回数が同じ本の割合・開閉の向きの最初と最後が同じ本の割合
   合否(見る前に決めた): 飽和(どれか)が 元 + 2 ポイント以内・|z| > 3 の割合が全次元で 元 × 1.5 + 0.2 ポイント以内・hj の比の中央 ≤ 1.0・a3 の比の中央 ≤ 1.0・
     step の比の中央 ≤ 1.0・グリッパの回数が同じ ≥ 99%。
   usage: RT_SET=t1 rt_guard.py <take.json>   印 RT_GUARD_PASS / RT_GUARD_FAIL"""
import json, os, sys
from pathlib import Path

import numpy as np

SET = os.environ.get("RT_SET", "t2")
ORIG = Path("work/t12demo") / SET / {"t2": "dgte_t2sm2", "t1": "dgte_t1sm4"}[SET]


def load(f):
    z = np.load(f, allow_pickle=True); e = json.loads(str(z["meta"]))["episodes"][0]
    a = np.asarray(z["action_0"], np.float64); s = np.asarray(z["state_0"], np.float64); n = int(e["steps"])
    a = a[:n]; p = s[:, :3]; q = s[:, 3:7] / np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
    g = np.sign(a[:, 6]); tog = int((g[1:] != g[:-1]).sum())
    rot = float(sum(2 * np.arccos(min(1.0, abs(float((q[i] * q[i + 1]).sum())))) for i in range(len(q) - 1)))
    return dict(a=a, ok=bool(e["success"]) and not bool(e["collided"]), steps=n, tog=tog, g0=g[0], g1=g[-1],
                a3=float(np.linalg.norm(np.diff(a[:, :6], n=3, axis=0), axis=1).mean()) if len(a) >= 4 else np.nan,
                hj=float(np.linalg.norm(np.diff(p, n=3, axis=0), axis=1).mean() / 0.05 ** 3) if len(p) >= 4 else np.nan,
                path=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), rot=rot)


def main():
    T = json.load(open(sys.argv[1])); O = []; N = []
    for on, out in sorted(T.items()):
        o = load(ORIG / on); n = load(out)
        if o["ok"] and n["ok"]: O.append(o); N.append(n)
    print(f"対 {len(O)} 本(一覧 {len(T)})")
    ao = np.concatenate([x["a"][:, :6] for x in O]); an = np.concatenate([x["a"][:, :6] for x in N])
    mu = ao.mean(0); sd = ao.std(0) + 1e-9

    def sat(a): return 100 * (np.abs(a) > 0.9).any(1).mean(), 100 * (np.abs(a[:, :3]) > 0.9).any(1).mean(), 100 * (np.abs(a[:, 3:]) > 0.9).any(1).mean()
    so, sn = sat(ao), sat(an)
    print(f"  飽和 |a|>0.9 の step の割合(どれか / 並進 / 回転): 元 {so[0]:.2f}% / {so[1]:.2f}% / {so[2]:.2f}%  → 新 {sn[0]:.2f}% / {sn[1]:.2f}% / {sn[2]:.2f}%")
    zo = 100 * (np.abs((ao - mu) / sd) > 3).mean(0); zn = 100 * (np.abs((an - mu) / sd) > 3).mean(0)
    print("  |z|>3 の割合(次元ごと %): 元 " + " ".join(f"{v:.2f}" for v in zo) + "  → 新 " + " ".join(f"{v:.2f}" for v in zn))
    print("  |a| の平均(次元ごと): 元 " + " ".join(f"{v:.3f}" for v in np.abs(ao).mean(0)) + "  → 新 " + " ".join(f"{v:.3f}" for v in np.abs(an).mean(0)))
    print("  |a| の最大(次元ごと): 元 " + " ".join(f"{v:.2f}" for v in np.abs(ao).max(0)) + "  → 新 " + " ".join(f"{v:.2f}" for v in np.abs(an).max(0)))
    med = {}
    for k in ("steps", "path", "rot", "a3", "hj"):
        v = np.array([[o[k], n[k]] for o, n in zip(O, N)], float); v = v[~np.isnan(v).any(1)]; med[k] = float(np.median(v[:, 1] / v[:, 0]))
        print(f"  {k:5s} 中央 元 {np.median(v[:, 0]):9.4f} → 新 {np.median(v[:, 1]):9.4f}  比の中央 {med[k]:.3f}  和の比 {v[:, 1].sum() / v[:, 0].sum():.3f}  新が小さい {int((v[:, 1] < v[:, 0]).sum())}/{len(v)}")
    tog = np.mean([o["tog"] == n["tog"] for o, n in zip(O, N)]); ends = np.mean([o["g0"] == n["g0"] and o["g1"] == n["g1"] for o, n in zip(O, N)])
    print(f"  グリッパの切り替えの回数が同じ {100 * tog:.1f}%・最初と最後の向きが同じ {100 * ends:.1f}%")
    bad = []
    if sn[0] > so[0] + 2: bad.append("飽和")
    if (zn > zo * 1.5 + 0.2).any(): bad.append("|z|>3 (次元 " + ",".join(str(i) for i in np.where(zn > zo * 1.5 + 0.2)[0]) + ")")
    for k in ("hj", "a3", "steps"):
        if med[k] > 1.0: bad.append(k)
    if tog < 0.99: bad.append("グリッパの回数")
    print("RT_GUARD_PASS" if not bad else "RT_GUARD_FAIL: " + "・".join(bad))


if __name__ == "__main__":
    main()
