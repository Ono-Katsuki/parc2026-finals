# 什器だけの逆転: 本当の状態を使う押し先生で解けるかの下見(測定専用)
import os, sys, re, json, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
K = float(os.environ.get("K", 25)); ZD = float(os.environ.get("ZD", .012)); TR = int(os.environ.get("TR", 0)); EPS = int(os.environ.get("EPS", 2)); CON = int(os.environ.get("CON", 0))
def jq(sim, n): return float(sim.data.qpos[sim.model.get_joint_qpos_addr(n)])
def plan(sc):
    g = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", sc.text, re.S).group(1); p, x = re.findall(r"\((Open|Close|Turnon|Turnoff)\s+([A-Za-z0-9_]+)", g, re.I)[0]; return p.lower(), x
def geoms(sim, jn):
    m = sim.model; root = m.jnt_bodyid[m.joint_name2id(jn)]; return [g for g in range(m.ngeom) if m.geom_bodyid[g] == root and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
def run(bp, ep):
    sc = M.Scene(bp); sc.ends = M.TX().end_states(BENCH[bp.stem]['source']) if os.environ.get('ENDS', '1') == '1' else []; sc.reset(ep); sim = sc.env.sim; m = sim.model; p, x = plan(sc); ph = 0; log = []
    if "cabinet" in x: jn = x.replace("_region", "_level")
    elif "stove" in x: jn = x + "_button"
    else: jn = x + "_microjoint"
    j = m.joint_name2id(jn); q0 = jq(sim, jn); yt = None; hq0 = np.asarray(sc.o['robot0_eef_quat']).copy()
    for t in range(300):
        e = sc.eef(); q = jq(sim, jn); gs = geoms(sim, jn)
        if p == "close" and "cabinet" in x:   # 取っ手の手前(+開く向き)へ降りて、閉じる向きへ押す
            ax = -np.asarray(sim.data.xaxis[j]); ax = ax / np.linalg.norm(ax)   # 開く向き(世界)
            h = max(gs, key=lambda g: float(sim.data.geom_xpos[g] @ ax)); hp = np.asarray(sim.data.geom_xpos[h]).copy()
            low = hp[2] < 1.0; pre = hp + ax * (float(os.environ.get("LSH", .03)) if low else .05); pre[2] = hp[2] + (float(os.environ.get("LZ", .014)) if low else ZD); yt = 90.0 if low else None   # 下の段: 手のひらが上の段の取っ手に当たるので手首を 90 度回して指先で押す
            if ph == 0:
                tg = pre.copy(); tg[2] = max(e[2], pre[2]) if np.linalg.norm(e[:2] - pre[:2]) > .02 else pre[2]
                if np.linalg.norm(e - pre) < .012: ph = 1
            if ph == 1: tg = e - ax * .08; tg[0] = pre[0] if abs(ax[1]) > .5 else tg[0]; tg[1] = pre[1] if abs(ax[0]) > .5 else tg[1]; tg[2] = pre[2]   # 止まるまで押し切る(人手の終わりは q +0.0016)
        elif "stove" in x:   # つまみの棒の端を、回したい向きへ弧に沿って押す
            c = np.asarray(sim.data.body_xpos[m.jnt_bodyid[j]])[:2]; th0 = np.deg2rad(-0.6) + q; sgn = -1 if p == "turnoff" else 1; r = float(os.environ.get("SR", -.042)); w = float(os.environ.get("SW", .034)); z = float(os.environ.get("SZ", .958))
            def pt(th): return np.r_[c + r * np.array([np.cos(th), np.sin(th)]) - np.sign(r) * sgn * w * np.array([-np.sin(th), np.cos(th)]), z]
            pre = pt(th0)
            if ph == 0:
                tg = pre.copy(); tg[2] = max(e[2], z) if np.linalg.norm(e[:2] - pre[:2]) > .015 else z
                if np.linalg.norm(e - pre) < .01: ph = 1
            if ph == 1: tg = pt(th0 + sgn * float(os.environ.get("SA", 1.0)))
            if ph == 1 and os.environ.get("FAR"): d_ = tg - e; tg = e + d_ / max(np.linalg.norm(d_), 1e-6) * float(os.environ["FAR"]); tg[2] = z   # 測定: 目標を遠くに置いて押す力を保つ
        elif "microwave" in x:   # 電子レンジ: 扉の縦の取っ手をつまんで、蝶番まわりの弧に沿って動かす(開けるのも閉めるのも同じ)
            hg = np.asarray(sim.data.body_xpos[m.jnt_bodyid[j]])[:2]; bar = max((g for g in range(m.ngeom) if m.geom_bodyid[g] == m.jnt_bodyid[j] and m.geom_type[g] == 3), key=lambda g: m.geom_size[g][1])
            hb = np.asarray(sim.data.geom_xpos[bar]).copy(); gz = hb[2] + float(os.environ.get("MGZ", .046)); grip = -1.0
            pan = max((g for g in range(m.ngeom) if m.geom_bodyid[g] == m.jnt_bodyid[j] and m.geom_type[g] == 6), key=lambda g: m.geom_size[g].max()); k = int(np.argmax(m.geom_size[pan][:2]))
            d = np.asarray(sim.data.geom_xmat[pan]).reshape(3, 3)[:2, k].copy(); d = d / np.linalg.norm(d); d = d if (hb[:2] - hg) @ d > 0 else -d
            no = (hb[:2] - hg) - ((hb[:2] - hg) @ d) * d; no = no / np.linalg.norm(no)   # 扉の外側の向き(取っ手のある側)
            yt = M.wr(2 * (np.degrees(np.arctan2(d[1], d[0])) - 90.0)) / 2   # 指の並びを扉の長さの向きに(180 度の周期)
            if p == "close" and q0 < -1.0:   # 開いた扉は取っ手に手が届かない → 扉の先を外側から押して閉める
                if t == 0:
                    L = 2 * float(m.geom_size[pan][k]); aq = abs(q0); dc = np.cos(aq) * d - np.sin(aq) * no; nc = np.sin(aq) * d + np.cos(aq) * no
                    sc.S = np.r_[hg + (L + .04) * d + .012 * no, float(os.environ.get("MZ", 1.065))]; sc.F = np.r_[hg + float(os.environ.get("MFR", .14)) * dc + float(os.environ.get("MFN", 0)) * nc, sc.S[2]]
                yt = None; grip = 1.0
                if ph == 0:
                    tg = sc.S
                    if np.linalg.norm(e - tg) < .012: ph = 5
                if ph == 5: tg = e + (sc.F - e) / max(np.linalg.norm(sc.F - e), 1e-6) * .04 if np.linalg.norm(sc.F - e) > .04 else sc.F
            elif ph == 0:
                tg = np.r_[hb[:2], max(float(os.environ.get("MTZ", 1.135)), gz)]
                if np.linalg.norm(e[:2] - hb[:2]) < .008: ph = 1
            if ph == 1:
                tg = np.r_[hb[:2], gz]
                if abs(e[2] - gz) < .006: ph = 2; tc = t
            if ph == 2:
                tg = np.r_[e[:2], gz]; grip = 1.0
                if t - tc > 8: ph = 3
            if ph == 3:
                dl = float(os.environ.get("MA", .3)) * (1 if p == "close" else -1); v = hb[:2] - hg; c, s_ = np.cos(dl), np.sin(dl)
                tg = np.r_[hg + np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]]), gz]; grip = 1.0
        elif p == "open" and "cabinet" in x:   # 取っ手の棒を指で挟んで、開く向きへ引く
            ax = -np.asarray(sim.data.xaxis[j]); ax = ax / np.linalg.norm(ax); h = max(gs, key=lambda g: float(sim.data.geom_xpos[g] @ ax)); hp = np.asarray(sim.data.geom_xpos[h]).copy()
            gp = hp + ax * float(os.environ.get("PSH", .036)); gp[2] = hp[2] + float(os.environ.get("PZ", .0)); w = float(sc.o["robot0_gripper_qpos"][0]); grip = -1.0
            if ph == 0:
                tg = gp.copy(); tg[2] = max(e[2], gp[2]) if np.linalg.norm(e[:2] - gp[:2]) > .008 else gp[2]
                if np.linalg.norm(e - gp) < .006 or (np.linalg.norm(e[:2] - gp[:2]) < .008 and abs(e[2] - getattr(sc, "zl", 9)) < 2e-4 and e[2] < gp[2] + .02): ph = 1; tc = t
                sc.zl = e[2]
            if ph == 1:
                tg = np.r_[e[:2], gp[2]]; grip = -1.0 if os.environ.get('HOOK', '1') == '1' else 1.0
                if t - tc > 10: ph = 2
            if ph == 2: tg = e + ax * .08; tg[2] = gp[2]; grip = -1.0 if os.environ.get('HOOK', '1') == '1' else 1.0
        else: return dict(task=bp.stem, ep=ep, skip="引く側")
        a = np.zeros(7); a[:3] = np.clip((tg - e) * K, -1, 1); a[6] = grip if ((p == 'open' and 'cabinet' in x) or 'microwave' in x) else 1.0   # 押す型は指を閉じたまま
        if yt is not None:
            ye = M.wr(yt - M.hand_yaw(sc.o['robot0_eef_quat'], hq0)); a[5] = float(np.clip(ye / M.YKR, -.3, .3))
            if (abs(ye) > 15 and ph == 0) or (abs(ye) > 6 and ph <= 1 and 'microwave' in x): a[2] = max(a[2], 0.0)   # 向きが合うまで降りない
        sc.step(a)
        if TR and t % TR == 0: print(f"  t{t:3d} ph{ph} w {float(sc.o['robot0_gripper_qpos'][0]):.4f} q {q:+.3f} e {np.round(e, 3)} tg {np.round(tg, 3)}")
        if CON and t == CON:   # 測定: 手が何に触れているか
            for i in range(sim.data.ncon):
                c_ = sim.data.contact[i]; n1, n2 = m.geom_id2name(c_.geom1) or m.body_id2name(m.geom_bodyid[c_.geom1]), m.geom_id2name(c_.geom2) or m.body_id2name(m.geom_bodyid[c_.geom2])
                if any(k in str(n1) + str(n2) for k in ("gripper", "finger", "robot0", "hand")): print("  接触", n1, "|", n2, np.round(c_.pos, 3), round(float(c_.dist), 4))
            print("  つまみ中心", np.round(sim.data.body_xpos[m.jnt_bodyid[j]], 3), "手", np.round(e, 3))
        if sc.done: break
    r = dict(task=bp.stem[:58], ep=ep, done=sc.done, collided=sc.collided(), steps=sc.t, q0=round(q0, 3), q=round(jq(sim, jn), 3), moved={k: round(v, 4) for k, v in sc.disp.items() if v > .001}); sc.env.close(); return r
BENCH = json.load(open('work/t3lite/fx_bddl/BENCH.json'))
for stem in (_av[1:] or sorted(BENCH)):
    for ep in range(EPS): print(run(Path("work/t3lite/fx_bddl") / (stem + ".bddl"), ep), flush=True)
