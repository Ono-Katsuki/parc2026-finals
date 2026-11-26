#!/usr/bin/env python3
"""★ 11/14 什器だけを動かす逆転(引き出し・コンロ・レンジ)の「状態だけで決まる先生」と頭の入力。
   t=0 に決まる 2 点(A = 触れ始めの手先の位置、B = 動かす先)と型だけで動く。段階を持たない(頭が写せる形)。
   型: 1 = 指を閉じて A→B の線に沿って押す / 2 = 指を開いたまま鉤にして引く / 3 = A でつまんで A→B を 90 度の弧(時計回り)でなぞる
   usage: fx4.py rule [stems…]          本当の形から A・B を作って規則で動かす(測定専用、SIG=点の誤差[m])
          fx4.py teach --out D --eps N   頭の手本(x 44 次元, y 7 次元)
          fx4.py eval --head H           頭で動かす(FXQ=Qwen の答えの json で A・B と型を差し替え)
          fx4.py dagger --head H --out D 頭で動かし、訪れた状態に先生の答えを付けて残す"""
import json, os, re, sys
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M; sys.argv = _av
import numpy as np
K = float(os.environ.get("K", 25)); AEMA = float(os.environ.get("AEMA", .3)); SIG = float(os.environ.get("SIG", 0)); TR = int(os.environ.get("TR", 0)); EPS = int(os.environ.get("EPS", 2)); LO = int(os.environ.get("LO", 0))
FXAN = float(os.environ.get("FXAN", 0))   # 手本: 奇数 ep だけ動かす行動に足す揺れ(ラベルは先生のまま = 戻り方を教える)
TOL = float(os.environ.get("FXTOL", .012)); HZ = float(os.environ.get("FXHZ", .073)); ARC = float(os.environ.get("FXARC", .3))
BD = Path(__file__).parent / "fx_bddl"; BENCH = json.load(open(BD / "BENCH.json"))
def jq(sim, n): return float(sim.data.qpos[sim.model.get_joint_qpos_addr(n)])
def goal(sc):
    g = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", sc.text, re.S).group(1); p, x = re.findall(r"\((Open|Close|Turnon|Turnoff)\s+([A-Za-z0-9_]+)", g, re.I)[0]; return p.lower(), x
NAME = {("close", "cabinet", 0): "top drawer front", ("close", "cabinet", 1): "bottom drawer front", ("open", "cabinet", 0): "drawer handle", ("open", "cabinet", 1): "drawer handle", ("turnon", "stove", 0): "stove knob", ("turnoff", "stove", 0): "stove knob", ("open", "microwave", 0): "microwave handle"}   # Qwen の "object" の答え
TYPE = {"top drawer front": (1, 0.0), "bottom drawer front": (1, 90.0), "drawer handle": (2, 0.0), "stove knob": (1, 0.0), "microwave handle": (3, None)}   # 名前 → (型, 手首の目標。None は A・B から)
def yaw3(A, B): v = A[:2] - hinge(A, B); return float(M.wr(2 * (np.degrees(np.arctan2(v[1], v[0])) - 90.0)) / 2)
def name_of(sc, A):
    p, x = goal(sc); k = "cabinet" if "cabinet" in x else "stove" if "stove" in x else "microwave"; return NAME.get((p, k, int(k == "cabinet" and A[2] < 1.0)))
def joint(x): return x.replace("_region", "_level") if "cabinet" in x else x + "_button" if "stove" in x else x + "_microjoint"
def points(sc):
    """本当の形から t=0 の (型, A, B, 手首の目標 yaw[度])。手本とラベルを作るためだけに使う"""
    sim = sc.env.sim; m = sim.model; p, x = goal(sc); jn = joint(x); j = m.joint_name2id(jn); b = m.jnt_bodyid[j]; q = jq(sim, jn)
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
    if "cabinet" in x:
        ax = -np.asarray(sim.data.xaxis[j]); ax = ax / np.linalg.norm(ax); h = max(gs, key=lambda g: float(sim.data.geom_xpos[g] @ ax)); hp = np.asarray(sim.data.geom_xpos[h]).copy()
        if p == "close":
            low = hp[2] < 1.0; A = hp + ax * (float(os.environ.get("FXLA", .014)) if low else .05); A[2] = hp[2] + (float(os.environ.get("FXLZ", .006)) if low else .012); return 1, A, A - ax * .25, (90.0 if low else 0.0)
        A = hp + ax * .036; return 2, A, A + ax * .25, 0.0
    if "stove" in x:
        c = np.asarray(sim.data.body_xpos[b])[:2]; th0 = np.deg2rad(-0.6) + q; sgn = -1 if p == "turnoff" else 1; r = -.042; w = .034
        pt = lambda th: np.r_[c + r * np.array([np.cos(th), np.sin(th)]) - np.sign(r) * sgn * w * np.array([-np.sin(th), np.cos(th)]), .958]
        A = pt(th0); u = pt(th0 + sgn * float(os.environ.get("FXSA", 1.0))) - A; return 1, A, A + u / np.linalg.norm(u) * .25, 0.0   # B は向きだけ使う。25cm 先に置いて点の誤差が向きに効きにくくする
    hg = np.asarray(sim.data.body_xpos[b])[:2]; bar = max((g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == 3), key=lambda g: m.geom_size[g][1]); hb = np.asarray(sim.data.geom_xpos[bar]).copy()
    if p != "open": return 0, None, None, 0.0
    A = np.r_[hb[:2], hb[2] + .046]; v = A[:2] - hg; Bp = np.r_[hg + np.array([v[1], -v[0]]), A[2]]   # 蝶番まわりに時計回り 90 度先
    return 3, A, Bp, float(M.wr(2 * (np.degrees(np.arctan2(v[1], v[0])) - 90.0)) / 2)
def hinge(A, B):   # 型 3: A を時計回りに 90 度回すと B になる中心
    d = B[:2] - A[:2]; return A[:2] - np.array([-(d[0] + d[1]) / 2, (d[0] - d[1]) / 2])
YTRK = int(os.environ.get("FXYTRK", 1)); SLB = float(os.environ.get("FXSLB", 0)); ZT = float(os.environ.get("FXZT", .006))   # SLB: 板に乗ったら手前へずらす(下の段は指が取っ手に掛かって逆効果 → 既定は切)
def rule(mode, e, A, B, w, dw, yerr, dz=1.0, opn=True):
    """状態だけで決まる先生: (型, 手先, A, B, 指の開き, 指の開きの変化, 手首の向きの残り[度、t=0 の目標から], 高さの変化, 一度開き切ったか) → 行動 7。
       a[5] は「t=0 の目標へ向ける分」との差(型 3 で扉の回りに合わせて手首を回す分だけ非 0)"""
    a = np.zeros(7); dxy = float(np.linalg.norm(e[:2] - A[:2]))
    if mode in (1, 2):
        u = (B - A) / np.linalg.norm(B - A); s = float((e - A) @ u); lat = (e - A) - s * u; grip = 1.0 if mode == 1 else -1.0
        if s > -TOL and np.linalg.norm(lat[:2]) < TOL and (abs(lat[2]) < (TOL if mode == 1 else .006) or (mode == 2 and -TOL < lat[2] < .03 and abs(dz) < 2e-4)): tg = e + u * .08 - lat   # 線の上: 止まるまで動かす。鉤は指が板に乗って止まった高さで引く(目標の高さに届かなくてよい)
        elif mode == 1 and SLB and dxy < .02 and e[2] - A[2] > ZT and abs(dz) < 2e-4 and abs(yerr) < 15: tg = e - u * SLB; tg[2] = A[2]   # 板の上に乗って止まった: 板から外れるまで手前へずらす(触れて合わせる = 点の誤差に強くする)
        else:
            tg = A.copy(); tg[2] = max(e[2], A[2]) if dxy > .02 else A[2]
            if mode == 1 and SLB and dxy < .02 and -TOL < s < 0: tg[:2] = (A + s * u)[:2]   # ずらした分は戻さない
        hold = abs(yerr) > 15 and dxy > TOL
    else:
        h = hinge(A, B); R0 = float(np.linalg.norm(A[:2] - h)); held = opn and .004 < w < .03 and abs(dw) < 1e-3; ye2 = yerr
        if held: v = e[:2] - h; v = v / np.linalg.norm(v) * R0; c, s_ = np.cos(-ARC), np.sin(-ARC); tg = np.r_[h + np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]]), A[2]]; grip = 1.0; v0 = A[:2] - h; ye2 = yerr + (float(M.wr(np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(v0[1], v0[0])))) if YTRK else 0.0)   # 扉が回った分だけ手首も回す
        elif dxy < .02 and (abs(e[2] - A[2]) < .006 or (w < .036 and dw < -1e-3)): tg = np.r_[e[:2], A[2]]; grip = 1.0   # 着いたら閉じる・閉じている途中は続ける
        else: tg = np.r_[A[:2], max(e[2], A[2] + HZ) if dxy > .008 else A[2]]; grip = -1.0
        hold = abs(yerr) > 6 and not held; a[5] = float(np.clip(ye2 / M.YKR, -.3, .3) - np.clip(yerr / M.YKR, -.3, .3))
    a[:3] = np.clip((tg - e) * K, -1, 1); a[6] = grip
    if hold: a[2] = max(a[2], 0.0)   # 向きが合うまで降りない
    return a
def feats(mode, e, A, B, w, dw, dz, yerr, st, opn):
    """頭の入力 44 次元 = 掴んで置く型と同じ並びの 40 + [型の 3 ビット, 手首の向きの残り/45]。掴んで置く型は末尾 4 つが 0"""
    r0 = A - e; r1 = B - e; held = opn and .004 < w < .03 and abs(dw) < 1e-3; oh = np.zeros(3, np.float32); oh[mode - 1] = 1
    return np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), r0, r1, [0.0, 0.0, np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], [0.0, 0.0], [float(opn), float(abs(dw) < 2e-4), float(held)], oh, [np.clip(yerr / 45, -1, 1)]]).astype(np.float32)
def norm_b(mode, A, B):   # 型 1・2 の B は向きだけ使う: 水平の向きへ 25cm・高さは A と同じに揃える(Qwen の答えを頭の手本と同じ形に。全課題共通の式)
    if mode == 3: return B
    d = np.r_[(B - A)[:2], 0.0]; n = float(np.linalg.norm(d)); return A + d / n * .25 if n > 1e-6 else B
QJ = {(r["task"], r["ep"]): r for r in json.load(open(os.environ["FXQ"]))} if os.environ.get("FXQ") else None   # Qwen の答え(fx_qeval.py の json)で動かす
def episode(sc, ep, act, rng, src):
    sc.ends = M.TX().end_states(src); sc.reset(ep); mode, A, B, yt = points(sc)
    if not mode: return None
    if QJ is not None:
        r = QJ.get((sc.bp.stem, ep)); t = TYPE.get((r or {}).get("name"))
        if t is None or "b" not in r: return dict(task=sc.bp.stem[:58], ep=ep, mode=0, done=False, collided=False, success=False, steps=300, moved={}, qwen=(r or {}).get("raw", "")[:80]), None, None
        mode = t[0]; A = np.array(r["a"]); B = norm_b(mode, A, np.array(r["b"])); yt = t[1] if t[1] is not None else yaw3(A, B)
    if SIG: A = A + rng.normal(0, SIG, 3); B = B + rng.normal(0, SIG, 3)
    q0 = np.asarray(sc.o["robot0_eef_quat"]).copy(); wp = zp = None; opn = False; PA = None; XS, YS = [], []; jn = joint(goal(sc)[1])
    while sc.t < 300 and not sc.done:
        e = sc.eef(); w = float(sc.o["robot0_gripper_qpos"][0]); dw = 0.0 if wp is None else w - wp; dz = 1.0 if zp is None else e[2] - zp; wp = w; zp = float(e[2]); opn = opn or w > .036
        yerr = float(M.wr(yt - M.hand_yaw(sc.o["robot0_eef_quat"], q0))); st = M.rawstate(sc.o).astype(np.float32).copy(); st[:3] = 0
        x = feats(mode, e, A, B, w, dw, dz, yerr, st, opn); ta = rule(mode, e, A, B, w, dw, yerr, dz, opn); XS.append(x); YS.append(ta); u = np.asarray(act(x, ta), float).copy()
        if FXAN and ep % 2: u[:3] = np.clip(u[:3] + rng.normal(0, FXAN, 3), -1, 1)
        if AEMA: PA = u[:3].copy() if PA is None else AEMA * u[:3] + (1 - AEMA) * PA; u[:3] = PA
        u[3] = u[4] = 0.0; u[5] = float(np.clip(yerr / M.YKR, -.3, .3)) + (float(u[5]) if abs(u[5]) > .02 else 0.0)   # 手首: t=0 の目標へ向ける分(全課題共通)+ 頭の出した差
        if TR and sc.t % TR == 0: print(f"  t{sc.t:3d} w {w:.4f} q {jq(sc.env.sim, jn):+.3f} e {np.round(e, 3)} A {np.round(A, 3)} a {np.round(u[:3], 2)} g {u[6]:+.0f} yerr {yerr:+.0f}", flush=True)
        sc.step(u)
    return dict(task=sc.bp.stem[:58], ep=ep, mode=mode, done=sc.done, collided=sc.collided(), success=sc.ok(), steps=sc.t, moved={k: round(v, 4) for k, v in sc.disp.items() if v > .001}, **sc.smooth()), np.stack(XS), np.stack(YS)
def main():
    from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
    cmd = _av[1]; args = _av[2:]; opt = {args[i][2:]: args[i + 1] for i in range(0, len(args) - 1) if args[i].startswith("--")}; stems = [s for i, s in enumerate(args) if not s.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))] or sorted(BENCH)
    if os.environ.get("SHARD"): k, n = map(int, os.environ["SHARD"].split("/")); stems = stems[k::n]
    hd = None
    if cmd in ("eval", "dagger"): import mini3 as X; hd = X.Head(opt["head"])   # dagger: 頭で動かし、訪れた状態に先生の答えを付けて全部残す
    out = Path(opt["out"]) if "out" in opt else None; rows = []; rng = np.random.default_rng(int(opt.get("seed", 0)) * 37 + LO)
    if out and cmd in ("teach", "dagger"): out.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        sc = M.Scene(BD / (stem + ".bddl"))
        for ep in range(LO, LO + EPS):
            r = episode(sc, ep, (lambda x, ta: hd(x)) if hd else (lambda x, ta: ta), rng, BENCH[stem]["source"])
            if r is None: print(stem[:50], "型なし(未対応)", flush=True); break
            rows.append(r[0]); print(json.dumps(r[0], ensure_ascii=False), f"| 累計 {sum(x['success'] for x in rows)}/{len(rows)}", flush=True)
            if out and r[1] is not None and ((cmd == "teach" and r[0]["success"]) or cmd == "dagger"): np.savez_compressed(out / f"{stem[:120]}_{ep}.npz", x=r[1], y=r[2])
        sc.env.close()
    if out and cmd == "eval": json.dump(rows, open(out, "w"), ensure_ascii=False)
    print(f"FX_DONE 成功 {sum(x['success'] for x in rows)}/{len(rows)} done {sum(x['done'] for x in rows)}", flush=True)
if __name__ == "__main__": main()
