#!/usr/bin/env python3
"""11/14 什器+置く型(G_*: 什器を戻す + 物を戻す の両方がゴール)の下見。本当の状態の先生: 什器の規則(fx4.rule)を什器の述語が成るまで → 掴んで置く先生(mini_dagger.Teacher)。
   usage: fx_cmp.py [stems…]   env EPS LO ORDER=fp(什器→物、既定)/pf(物→什器)   終わりの印 FXCMP_DONE"""
import json, os, sys
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, str(Path(__file__).parent)); import mini_dagger as M, fx4 as F; sys.argv = _av
import numpy as np
EPS = int(os.environ.get("EPS", 2)); LO = int(os.environ.get("LO", 0)); ORDER = os.environ.get("ORDER", "fp"); RP = int(os.environ.get("RP", 0)); TRQ = int(os.environ.get("TRQ", 0))
def fx_ok(sc):
    env = sc.env.env; return all(env._eval_predicate(s) for s in env.parsed_problem["goal_state"] if s[0].lower() in ("open", "close", "turnon", "turnoff"))
def obj_ok(sc):
    env = sc.env.env; return all(env._eval_predicate(s) for s in env.parsed_problem["goal_state"] if s[0].lower() not in ("open", "close", "turnon", "turnoff"))
def main():
    from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
    stems = _av[1:] or sorted(k for k in F.BENCH if k.startswith("G_")); rows = []
    for stem in stems:
        sc = M.Scene(F.BD / (stem + ".bddl"))
        for ep in range(LO, LO + EPS):
            sc.ends = M.TX().end_states(F.BENCH[stem]["source"]); sc.reset(ep); mode, A, B, yt = F.points(sc); q0 = np.asarray(sc.o["robot0_eef_quat"]).copy()
            tpl = 0; T = M.Teacher(); wp = zp = None; opn = False; PA = None; tf = tp = None; ph = ORDER[0]; hold = 0
            while sc.t < 300 and not sc.done:
                e = sc.eef(); w = float(sc.o["robot0_gripper_qpos"][0]); dw = 0.0 if wp is None else w - wp; dz = 1.0 if zp is None else e[2] - zp; wp = w; zp = float(e[2]); opn = opn or w > .036
                if ph == "f" and fx_ok(sc):
                    hold += 1
                    if hold > 3: tf = sc.t; ph = "p" if ORDER == "fp" else "x"
                if ph == "p" and ORDER == "pf" and obj_ok(sc) and w > .036: tp = sc.t; ph = "f"
                if ph == "f" and RP and sc.t - tpl >= RP: mode, A, B, yt = F.points(sc); PA = None; tpl = sc.t   # ★ 11/16 押し直し: 什器が戻り切らないとき、いまの状態から点を取り直す(合成場面のコンロは q 1.11 から始まり 1 押しで足りない)
                if ph == "f":
                    yerr = float(M.wr(yt - M.hand_yaw(sc.o["robot0_eef_quat"], q0))); u = np.asarray(F.rule(mode, e, A, B, w, dw, yerr, dz, opn), float).copy()
                    PA = u[:3].copy() if PA is None else .3 * u[:3] + .7 * PA; u[:3] = PA; u[3] = u[4] = 0.0; u[5] = float(np.clip(yerr / M.YKR, -.3, .3))
                elif ph == "p":
                    u = np.asarray(T.act(e, sc.op(), sc.tgt, w, sc.o0), float).copy(); yerr = float(M.wr(0 - M.hand_yaw(sc.o["robot0_eef_quat"], q0))); u[5] = float(np.clip(yerr / M.YKR, -.3, .3))
                else: u = np.zeros(7); u[6] = -1
                sc.step(u)
                if TRQ and sc.t % TRQ == 0: sim = sc.env.sim; print(f"  t{sc.t:3d} ph {ph} mode {mode} q {[round(float(sim.data.qpos[sim.model.get_joint_qpos_addr(n)]), 3) for n in sim.model.joint_names if n.endswith('_button') or n.endswith('_level')]} e {np.round(e, 3)} A {np.round(A, 3)} B {np.round(B, 3)} w {w:.3f} 持上 {sc.lift:.3f}", flush=True)
            r = dict(task=stem[:50], ep=ep, done=sc.done, collided=sc.collided(), success=sc.ok(), steps=sc.t, t_fx=tf, t_obj=tp, fx=bool(fx_ok(sc)), obj=bool(obj_ok(sc)), lift=round(sc.lift, 3), moved={k: round(v, 4) for k, v in sc.disp.items() if v > .001})
            rows.append(r); print(json.dumps(r, ensure_ascii=False), f"| 累計 {sum(x['success'] for x in rows)}/{len(rows)}", flush=True)
        sc.env.close()
    print(f"FXCMP_DONE 成功 {sum(x['success'] for x in rows)}/{len(rows)}", flush=True)
if __name__ == "__main__": main()
