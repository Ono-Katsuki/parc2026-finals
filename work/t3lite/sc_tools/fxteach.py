# 什器だけの逆転: 本当の状態を使う押し先生で解けるかの下見(測定専用)
import os, sys, re, json, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
K = float(os.environ.get("K", 10)); ZD = float(os.environ.get("ZD", .012)); TR = int(os.environ.get("TR", 0)); EPS = int(os.environ.get("EPS", 2))
def jq(sim, n): return float(sim.data.qpos[sim.model.get_joint_qpos_addr(n)])
def plan(sc):
    g = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", sc.text, re.S).group(1); p, x = re.findall(r"\((Open|Close|Turnon|Turnoff)\s+([A-Za-z0-9_]+)", g, re.I)[0]; return p.lower(), x
def geoms(sim, jn):
    m = sim.model; root = m.jnt_bodyid[m.joint_name2id(jn)]; return [g for g in range(m.ngeom) if m.geom_bodyid[g] == root and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
def run(bp, ep):
    sc = M.Scene(bp); sc.reset(ep); sim = sc.env.sim; m = sim.model; p, x = plan(sc); ph = 0; log = []
    if "cabinet" in x: jn = x.replace("_region", "_level")
    elif "stove" in x: jn = x + "_button"
    else: jn = x + "_microjoint"
    j = m.joint_name2id(jn); q0 = jq(sim, jn)
    for t in range(300):
        e = sc.eef(); q = jq(sim, jn); gs = geoms(sim, jn)
        if p == "close" and "cabinet" in x:   # 取っ手の手前(+開く向き)へ降りて、閉じる向きへ押す
            ax = -np.asarray(sim.data.xaxis[j]); ax = ax / np.linalg.norm(ax)   # 開く向き(世界)
            h = max(gs, key=lambda g: float(sim.data.geom_xpos[g] @ ax)); hp = np.asarray(sim.data.geom_xpos[h]).copy()
            pre = hp + ax * .05; pre[2] = hp[2] + ZD
            if ph == 0:
                tg = pre.copy(); tg[2] = max(e[2], pre[2]) if np.linalg.norm(e[:2] - pre[:2]) > .02 else pre[2]
                if np.linalg.norm(e - pre) < .012: ph = 1
            if ph == 1: tg = pre - ax * (.05 + .02 + abs(q)) ; tg[2] = pre[2]
        elif "stove" in x:   # つまみの棒の端を、回したい向きへ弧に沿って押す
            c = np.asarray(sim.data.body_xpos[m.jnt_bodyid[j]])[:2]; th0 = np.deg2rad(-0.6) + q; sgn = -1 if p == "turnoff" else 1; r = float(os.environ.get("SR", .034)); w = float(os.environ.get("SW", .022)); z = float(os.environ.get("SZ", .935))
            def pt(th): return np.r_[c + r * np.array([np.cos(th), np.sin(th)]) - sgn * w * np.array([-np.sin(th), np.cos(th)]), z]
            pre = pt(th0)
            if ph == 0:
                tg = pre.copy(); tg[2] = max(e[2], z) if np.linalg.norm(e[:2] - pre[:2]) > .015 else z
                if np.linalg.norm(e - pre) < .01: ph = 1
            if ph == 1: tg = pt(th0 + sgn * float(os.environ.get("SA", .5)))
        elif p == "close":   # 電子レンジ: 扉の外側の面を、閉じる向きへ弧に沿って押す
            hg = np.asarray(sim.data.body_xpos[m.jnt_bodyid[j]])[:2]; pan = max(gs, key=lambda g: m.geom_size[g][0]); d = np.asarray(sim.data.geom_xmat[pan]).reshape(3, 3)[:2, 0]
            if (np.asarray(sim.data.geom_xpos[pan])[:2] - hg) @ d < 0: d = -d
            th = np.arctan2(d[1], d[0]); r = float(os.environ.get("MR", .17)); w = float(os.environ.get("MW", .04)); z = float(os.environ.get("MZ", 1.0))
            def pt(th): return np.r_[hg + r * np.array([np.cos(th), np.sin(th)]) - w * np.array([-np.sin(th), np.cos(th)]), z]
            pre = pt(th)
            if ph == 0:
                tg = pre.copy()
                if np.linalg.norm(e - pre) < .015: ph = 1
            if ph == 1: tg = pt(th + float(os.environ.get("MA", .4)))
        else: return dict(task=bp.stem, ep=ep, skip="引く側")
        a = np.zeros(7); a[:3] = np.clip((tg - e) * K, -1, 1); a[6] = 1.0   # 指は閉じたまま
        sc.step(a)
        if TR and t % TR == 0: print(f"  t{t:3d} ph{ph} q {q:+.3f} e {np.round(e, 3)} tg {np.round(tg, 3)}")
        if sc.done: break
    r = dict(task=bp.stem[:58], ep=ep, done=sc.done, collided=sc.collided(), steps=sc.t, q0=round(q0, 3), q=round(jq(sim, jn), 3), moved={k: round(v, 4) for k, v in sc.disp.items() if v > .001}); sc.env.close(); return r
for stem in _av[1:]:
    for ep in range(EPS): print(run(Path("work/t3lite/fx_bddl") / (stem + ".bddl"), ep), flush=True)
