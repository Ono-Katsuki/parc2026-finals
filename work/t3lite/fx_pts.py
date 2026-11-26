"""★ 11/21 測定専用: 什器だけの課題の本当の点。fx4.points の写し(mini_dagger を読まない = 評価の過程に乱数や上書きの副作用を入れない)。
   points(sim, bddl の文) → (型, A, B, 手首の目標 yaw[度])。型 0 = 未対応(レンジを閉じる)。既定の値は fx4.py と同じ(FXLA .014・FXLZ .006・FXSA 1.0)。
   使う所: work/eval_t3_policy.py の測定の口(置き場 work/t3lite/fxh/fxgt。旗のファイル work/t3lite/fxh/FXGT_ON か 環境変数 PARC_T3_FXGT)。
   写しが元と同じ答えを出すことは fx_pts_check.py で確かめる(12 課題 × 2 本)。"""
import re
import numpy as np
wr = lambda a, m=360: (a + m / 2) % m - m / 2
def goal(text):
    g = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S).group(1); p, x = re.findall(r"\((Open|Close|Turnon|Turnoff)\s+([A-Za-z0-9_]+)", g, re.I)[0]; return p.lower(), x
def joint(x): return x.replace("_region", "_level") if "cabinet" in x else x + "_button" if "stove" in x else x + "_microjoint"
def points(sim, text):
    m = sim.model; p, x = goal(text); jn = joint(x); j = m.joint_name2id(jn); b = m.jnt_bodyid[j]; q = float(sim.data.qpos[m.get_joint_qpos_addr(jn)])
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
    if "cabinet" in x:
        ax = -np.asarray(sim.data.xaxis[j]); ax = ax / np.linalg.norm(ax); h = max(gs, key=lambda g: float(sim.data.geom_xpos[g] @ ax)); hp = np.asarray(sim.data.geom_xpos[h]).copy()
        if p == "close":
            low = hp[2] < 1.0; A = hp + ax * (.014 if low else .05); A[2] = hp[2] + (.006 if low else .012); return 1, A, A - ax * .25, (90.0 if low else 0.0)
        A = hp + ax * .036; return 2, A, A + ax * .25, 0.0
    if "stove" in x:
        c = np.asarray(sim.data.body_xpos[b])[:2]; th0 = np.deg2rad(-0.6) + q; sgn = -1 if p == "turnoff" else 1; r = -.042; w = .034
        pt = lambda th: np.r_[c + r * np.array([np.cos(th), np.sin(th)]) - np.sign(r) * sgn * w * np.array([-np.sin(th), np.cos(th)]), .958]
        A = pt(th0); u = pt(th0 + sgn * 1.0) - A; return 1, A, A + u / np.linalg.norm(u) * .25, 0.0
    hg = np.asarray(sim.data.body_xpos[b])[:2]; bar = max((g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == 3), key=lambda g: m.geom_size[g][1]); hb = np.asarray(sim.data.geom_xpos[bar]).copy()
    if p != "open": return 0, None, None, 0.0
    A = np.r_[hb[:2], hb[2] + .046]; v = A[:2] - hg; Bp = np.r_[hg + np.array([v[1], -v[0]]), A[2]]
    return 3, A, Bp, float(wr(2 * (np.degrees(np.arctan2(v[1], v[0])) - 90.0)) / 2)
