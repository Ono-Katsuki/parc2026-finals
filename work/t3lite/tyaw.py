#!/usr/bin/env python3
"""★ 11/10 夜 本当の位置の先生に「物の座標で決めた掴む点」と「手先の yaw」を足して、手本にある回し掴みが u40 を解くかの上限を測る(測定専用)。
usage: tyaw.py 課題名の一部[,…] eps(例 0,1) out.jsonl   env: OFF="x,y,z"(物の座標 m) YAW=obj|数値(開始時からの度) YC(物の yaw に足す度) YMAX KR VERB"""
import json, os, re, sys
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from pathlib import Path
from scipy.spatial.transform import Rotation as Rt
keys, eps, out = _av[1].split(","), [int(x) for x in _av[2].split(",")], _av[3]
OFF = np.array([float(x) for x in os.environ.get("OFF", "0,0,0").split(",")]); YAW = os.environ.get("YAW", "obj"); YC = float(os.environ.get("YC", 0)); YMAX = float(os.environ.get("YMAX", 80)); KR = float(os.environ.get("KR", 20)); VERB = int(os.environ.get("VERB", 0))
wr = lambda a, m=360: (a + m / 2) % m - m / 2
BD = Path(os.environ.get("BDDL", "work/t3_u55")); ID = Path(os.environ.get("INIT", "work/t3_u55_init"))   # ★ 11/11 BDDL=work/t3lite/gtr_bddl で 78 課題の側(init は順方向の終わり+ずらし)
names = sorted(f.stem for f in BD.glob("*.bddl")) if os.environ.get("BDDL") else [l.strip() for l in open("work/evalcfg/t3_u40.txt") if l.strip() and not l.startswith("#")]
DONE_ = {json.loads(l)["task"] for l in open(out)} if Path(out).exists() else set()   # ★ 11/11 途中から続ける
with open(out, "a") as fo:
    for n in [x for x in names if any(k in x for k in keys)]:
        bp = BD / f"{n}.bddl"; ip = ID / f"{n}.pruned_init"
        if n in DONE_: continue
        try: sc = M.Scene(bp, torch.load(ip, weights_only=False) if ip.exists() else None); sc.reset(eps[0])
        except BaseException as e_: print("環境失敗", n[:70], type(e_).__name__, flush=True); continue   # ★ 11/11 場面を作れない課題(RandomizationError → pdb)で全体が止まった
        for ep in eps:
            sc.reset(ep); T = M.Teacher(); q0 = sc.o.get(sc.obj + "_quat")
            if os.environ.get("RIMC") and M.rvis_of(sc.obj): T.rim = ((0.0, 0.0), 0.0); T.rimvis = M.rvis_of(sc.obj)   # ★ 11/11 提出の規則と同じ縁つまみ(種類ごとの定数)
            if os.environ.get("RIMC") and os.environ.get("NESTZ") and T.rimvis:   # ★ 11/14 測定専用: 高さだけ本当の縁の上(傾いた入れ子の椀)。半径と向きは提出の規則のまま
                T.rimvis = (T.rimvis[0], M.rim_geometry(sc.env, sc.obj)[1] - sc.op()[2] + float(os.environ.get("NESTDZ", 0)))
            if os.environ.get("RIM") and any(k in sc.obj for k in os.environ.get("RIM_KEYS", "bowl,plate,mug").split(",")): T.rim = M.rim_of(sc)   # ★ 11/11 tsearch_v2 と同じ縁つまみ(本当の形 = 測定専用)
            if q0 is None: print("向きが読めない", n); continue
            R0 = Rt.from_quat(sc.o["robot0_eef_quat"]); oy = Rt.from_quat(q0).as_euler("xyz", degrees=True)[2]
            th = float(np.clip(wr(oy + YC, 180) if YAW == "obj" else float(YAW), -YMAX, YMAX)); offw0 = Rt.from_quat(q0).apply(OFF); o0 = sc.o0 + offw0; hz = float(o0[2]) + M.HOVER; ymax = 0.0
            if T.rim is not None and os.environ.get("RIMROT"):   # ★ 11/11 手先を回すなら縁の壁も同じだけ回す(指が壁を挟む向きを保つ。測定専用)
                c_, s_ = np.cos(np.radians(th)), np.sin(np.radians(th)); T.rim = (np.array([c_ * T.rim[0][0] - s_ * T.rim[0][1], s_ * T.rim[0][0] + c_ * T.rim[0][1]]), T.rim[1]) + tuple(T.rim[2:])
            TYPED = os.environ.get("TYPED"); pl_ = M.yaw_plan(sc.obj, oy) if TYPED else None   # ★ 11/11 昼 TYPED: 提出の形(型の定数は名前から・ずれは yaw だけで回す・置く的のずれは開始時に固定・yaw は Teacher の中)
            if TYPED:
                OFFT = M.gyaw_of(sc.obj)[0] if pl_ else np.zeros(3); offw0 = pl_[0] if pl_ else np.zeros(3); th = pl_[1] if pl_ else 0.0; T.th = None if os.environ.get('NOHOLD') and not pl_ else th; o0 = sc.o0 + offw0; qh0 = np.asarray(sc.o["robot0_eef_quat"]).copy()   # ★ 11/11 型でない物も yaw を 0 に保つ(保たないと縁つまみが 7 本落ちた。NOHOLD=1 で従来)
            NOFF = None
            if os.environ.get("NESTC") and T.rimvis:   # ★ 11/14 測定専用: 傾いた椀の「手先側(±y)の壁の上端」が種類の定数の縁の点になるような仮の原点(知覚が縁を答えられたら、の上限)
                V_ = M.geom_verts(sc.env, sc.obj); c_ = V_[V_[:, 2] > V_[:, 2].max() - 0.03][:, :2].mean(0); NOFF = {}
                for sg_ in (1, -1):
                    W_ = V_[(np.abs(V_[:, 0] - c_[0]) < 0.012) & ((V_[:, 1] - c_[1]) * sg_ > 0.02)]; zt_ = W_[:, 2].max(); Wt_ = W_[W_[:, 2] > zt_ - 0.004]
                    NOFF[sg_] = np.array([c_[0], Wt_[:, 1].mean() - sg_ * T.rimvis[0], zt_ - T.rimvis[1]]) - sc.op()
                if os.environ.get("NESTC") == "hi": T.rimsg = max(NOFF, key=lambda k_: NOFF[k_][2])   # 上端が高い側の壁(下の椀の縁より上に出ている側)
                print("  NESTC", {k: np.round(v, 3).tolist() for k, v in NOFF.items()}, flush=True)
            P_ = [sc.eef().copy()]; PA = None; AE = float(os.environ.get("AEMA", 0))   # ★ 11/11 提出サーバと同じ並進の指数平均 + 滑らかさの項目(測定専用)
            while sc.t < M.MAXS and not sc.done:
                e = sc.eef(); op = sc.op(); w = float(sc.o["robot0_gripper_qpos"][0]); offw = Rt.from_quat(sc.o[sc.obj + "_quat"]).apply(OFF)
                tg = None if sc.tgt is None else sc.tgt + [offw[0], offw[1], 0]; a = None if TYPED else T.act(e, op + offw, tg, w, o0)
                if TYPED:
                    cy_, sy_ = np.cos(np.radians(M.yaw_of(sc.o[sc.obj + "_quat"]))), np.sin(np.radians(M.yaw_of(sc.o[sc.obj + "_quat"]))); offw = np.array([cy_ * OFFT[0] - sy_ * OFFT[1], sy_ * OFFT[0] + cy_ * OFFT[1], OFFT[2]])
                    tg = None if sc.tgt is None else sc.tgt + [offw0[0], offw0[1], 0]; offw = offw + (NOFF[T.rimsg if getattr(T, "rimsg", None) else 1 if (e - op)[1] >= 0 else -1] if NOFF else 0); a = T.act(e, op + offw, tg, w, o0, y=M.hand_yaw(sc.o["robot0_eef_quat"], qh0))
                y = (Rt.from_quat(sc.o["robot0_eef_quat"]) * R0.inv()).as_euler("xyz", degrees=True)[2]; err = wr(th - y); ymax = max(ymax, abs(y))
                if not TYPED: a[5] = np.clip(err / KR, -0.3, 0.3)
                if os.environ.get('YEPS'): a[5] = float(os.environ['YEPS'])   # ★ 11/11 測定専用: yaw を戻さず回転の指令を 0 でない一定値にするだけ(制御器が向きの目標を今の向きに置き直すかどうかの切り分け)
                if not TYPED and abs(err) > 15 and w > 0.036 and a[6] < 0 and a[2] < 0 and e[2] < hz + 0.02: a[2] = 0.0   # 回し切るまで降りない
                if VERB and sc.t % VERB == 0: print(f"t{sc.t:3d} yaw {y:+6.1f}→{th:+6.1f} 水平 {np.linalg.norm((e-op-offw)[:2])*100:5.1f} 手-掴む点 z {(e[2]-op[2]-offw[2])*100:+5.1f} 物の上がり {(op[2]-sc.o0[2])*100:+5.1f} 指 {w:.4f} {'閉' if a[6]>0 else '開'}" + ("" if sc.tgt is None else f" 置き場まで {np.linalg.norm((op-sc.tgt)[:2])*100:5.1f}") + f" 行動 {np.round(a[:3], 2)} 物z {op[2]:.3f}" + " 手先 " + str(np.round(e, 2)) + " 動いた物 " + str({k[:12]: round(v, 3) for k, v in sc.disp.items() if v > 0.001}), flush=True)
                if AE: PA = a[:3].copy() if PA is None else AE * a[:3] + (1 - AE) * PA; a[:3] = PA
                sc.step(a); P_.append(sc.eef().copy())
                if os.environ.get("TRK") and sc.t % int(os.environ.get("TRKN", 10)) == 0:   # ★ 11/11 名指しの物の位置を追う(測定専用。下の物が一緒に付いて来るかを見る)
                    ev = sc.env.env; print(f"   t{sc.t:3d} 手 {np.round(sc.eef(), 3)} 指 {float(sc.o['robot0_gripper_qpos'][0]):.3f} " + ' '.join(f'{n} {np.round(ev.sim.data.body_xpos[ev.obj_body_id[n]], 3)}' for n in os.environ['TRK'].split(',')) + f' 目標 {np.round(sc.tgt, 3)}', flush=True)
                if os.environ.get("GCON") and sc.t % int(os.environ.get("GCON")) == 0:   # ★ 11/11 指・手が何に触れているか(測定専用。手が降りられない原因を見る)
                    ev = sc.env.env; mdl = ev.sim.model; gn = lambda g: mdl.geom_id2name(g) or mdl.body_id2name(mdl.geom_bodyid[g]) or "?"; hit = set()
                    for ci in range(ev.sim.data.ncon):
                        cn = ev.sim.data.contact[ci]; a_, b_ = gn(cn.geom1), gn(cn.geom2)
                        for x_, y_ in ((a_, b_), (b_, a_)):
                            if ("gripper0" in x_ or "robot0" in x_) and not ("gripper0" in y_ or "robot0" in y_): hit.add(x_.replace("gripper0_", "")[:22] + "→" + y_[:40])
                    print(f"   t{sc.t:3d} 触れている {sorted(hit)}", flush=True)
            col = {k: round(v, 3) for k, v in sc.disp.items() if v > 0.001}
            r = {"task": n, "ep": ep, "ok": bool(sc.ok()), "done": bool(sc.done), "col": col, "steps": sc.t, "lift": round(float(sc.lift), 3), "obj_yaw": round(float(oy), 1), "th": round(th, 1), "ymax": round(ymax, 1), "off": OFF.tolist(), "tgtd": None if sc.tgt is None else round(float(np.linalg.norm((sc.op() - sc.tgt)[:2])), 3), "sup": {k: round(float(v), 4) for k, v in getattr(sc, "disp2", {}).items()}, "mv_t": dict(getattr(sc, "mv_t", {}))}
            try:
                from pipeline.total_score import compute_sparc
                PP = np.stack(P_); sp_ = np.linalg.norm(np.diff(PP, axis=0), axis=1); r["aj"] = round(float(np.linalg.norm(np.diff(PP, 3, axis=0) / 0.05 ** 3, axis=1).mean()), 2); r["sparc"] = round(float(compute_sparc(PP, 0.05)), 2); r["still"] = round(float((sp_ < 0.003).mean()), 3); r["cpl"] = round(float(sp_.sum()), 3)
            except Exception as e_: r["aj"] = None
            try:   # ★ 11/11 終わりに物が何に載っているか(運営の判定は「動かない場面に触れている」が条件。別の動く物の上は不成立)
                ev = sc.env.env; mdl = ev.sim.model; ob_g = {mdl.geom_name2id(g) for g in ev.get_object(sc.obj).contact_geoms}; rest = set()
                for ci in range(ev.sim.data.ncon):
                    cn = ev.sim.data.contact[ci]
                    for ga, gb in ((cn.geom1, cn.geom2), (cn.geom2, cn.geom1)):
                        if ga in ob_g and gb not in ob_g: rest.add(re.sub(r"_g\d+$|_collision$", "", mdl.geom_id2name(gb) or mdl.body_id2name(mdl.geom_bodyid[gb]) or "?"))
                r["rest"] = sorted(rest); r["dz"] = round(float(sc.op()[2] - sc.o0[2]), 3)
            except Exception as e_: r["rest"] = ["?" + type(e_).__name__]
            if os.environ.get("GOALS"):   # ★ 11/11 終わったときにゴールの条件を 1 つずつ(測定専用)
                ev_ = sc.env.env
                for g_ in ev_.parsed_problem["goal_state"]:
                    try: v_ = ev_._eval_predicate(g_)
                    except Exception as x_: v_ = type(x_).__name__
                    print("   ゴール", g_, "→", v_, flush=True)
                mdl_ = ev_.sim.model; gn_ = lambda g: mdl_.body_id2name(mdl_.geom_bodyid[g]) or "?"; hit_ = set()
                for ci in range(ev_.sim.data.ncon):
                    cn = ev_.sim.data.contact[ci]; a_, b_ = gn_(cn.geom1), gn_(cn.geom2)
                    if sc.obj in a_ and sc.obj not in b_: hit_.add(b_[:40])
                    if sc.obj in b_ and sc.obj not in a_: hit_.add(a_[:40])
                print("   物が触れている", sorted(hit_), flush=True)
                for h_ in sorted(hit_):
                    try: print("     ", h_, np.round(ev_.sim.data.body_xpos[mdl_.body_name2id(h_)], 3), flush=True)
                    except Exception: pass
                print("   物", np.round(sc.op(), 3), "置き場", None if sc.tgt is None else np.round(sc.tgt, 3), "領域", sc.region, flush=True)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush(); print(f"{n[:70]} ep{ep} 成功 {r['ok']} done {r['done']} 衝突 {col} step {sc.t} 持ち上げ {r['lift']} 物 yaw {oy:+.0f} 目標 {th:+.0f} 届いた {ymax:.0f} 置き場まで {r['tgtd']}", flush=True)
        sc.env.close()
print("TYAW_DONE")
