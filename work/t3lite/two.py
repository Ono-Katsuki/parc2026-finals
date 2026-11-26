"""2 物体の課題を本当の位置の規則で順に解けるか(上限の測定専用)。切り替えは「置けて・指が開いた」ら次の物へ(本当の位置で判定)。
usage: two.py 課題名の一部 eps out.jsonl   env: ORDER=bddl|near|far  VERB=n"""
import json, os, re, sys
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from pathlib import Path
key, eps, out = _av[1], [int(x) for x in _av[2].split(",")], _av[3]
BD = Path(os.environ["BDDL"]); ID = Path(os.environ["INIT"]); VERB = int(os.environ.get("VERB", 0)); ORDER = os.environ.get("ORDER", "bddl"); AE = float(os.environ.get("AEMA", 0)); STALL = int(os.environ.get("STALL", 0)); SAVE = os.environ.get("SAVE")
with open(out, "a") as fo:
    for n in sorted(f.stem for f in BD.glob("*.bddl") if key in f.stem):
        bp = BD / f"{n}.bddl"; ip = ID / f"{n}.pruned_init"; sc = M.Scene(bp, torch.load(ip, weights_only=False) if ip.exists() else None)
        gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", sc.text, re.S); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1))
        for ep in eps:
            sc.reset(ep); e0 = sc.eef(); G = list(gm)
            if ORDER != "bddl": G.sort(key=lambda g: np.linalg.norm((np.asarray(sc.o[g[0] + "_pos"]) - e0)[:2]), reverse=ORDER == "far")
            qh0 = np.asarray(sc.o["robot0_eef_quat"]).copy(); PA = None; sw = []; trig = []
            for gi, (ob, rg) in enumerate(G):
                sc.obj, sc.region = ob, rg; sc.o0 = np.asarray(sc.o[ob + "_pos"]).copy(); sc.tgt = np.asarray(sc.env.sim.data.get_site_xpos(rg)).copy()
                T = M.Teacher(); T.th = 0.0
                still = 0; pe = None; t0 = sc.t
                if os.environ.get("RIMC") and M.rvis_of(ob): T.rim = ((0.0, 0.0), 0.0); T.rimvis = M.rvis_of(ob)
                while sc.t < M.MAXS and not sc.done:
                    e = sc.eef(); op = sc.op(); w = float(sc.o["robot0_gripper_qpos"][0])
                    placed = np.linalg.norm((op - sc.tgt)[:2]) < 0.04 and op[2] - sc.o0[2] < 0.02 and np.linalg.norm((sc.o0 - op)[:2]) > 0.04
                    if STALL:   # 提出の形の引き金: 指が開いたまま手先が STALL step 止まった(腕の状態だけ)→ 見直す
                        still = still + 1 if (w > 0.036 and pe is not None and np.linalg.norm(e - pe) < 0.001 and sc.t - t0 > 10) else 0; pe = e.copy()
                        if still >= STALL:
                            trig.append((sc.t, bool(placed)))
                            if SAVE: np.savez_compressed(f"{SAVE}/{n[:40]}_{ep}_{len(trig)}.npz", img=np.asarray(sc.o["agentview_image"], np.uint8), ins=sc.env.language_instruction, t=sc.t, objs={g[0]: np.asarray(sc.o[g[0] + "_pos"]) for g in G}, tgts={g[0]: np.asarray(sc.env.sim.data.get_site_xpos(g[1])) for g in G}, placed=bool(placed), cur=ob)
                            if placed and gi + 1 < len(G): break
                            still = 0
                    elif placed and w > 0.036 and gi + 1 < len(G): break
                    a = T.act(e, op, sc.tgt, w, sc.o0, y=M.hand_yaw(sc.o["robot0_eef_quat"], qh0))
                    if AE: PA = a[:3].copy() if PA is None else AE * a[:3] + (1 - AE) * PA; a[:3] = PA
                    if VERB and sc.t % VERB == 0: print(f"t{sc.t:3d} {ob[:14]} 水平 {np.linalg.norm((e-op)[:2])*100:5.1f} 手-物 z {(e[2]-op[2])*100:+5.1f} 置き場まで {np.linalg.norm((op-sc.tgt)[:2])*100:5.1f} 指 {w:.4f} 行動 {np.round(a[:3],2)} {'閉' if a[6]>0 else '開'}", flush=True)
                    sc.step(a)
                sw.append(sc.t)
            r = {"task": n, "ep": ep, "ok": bool(sc.ok()), "done": bool(sc.done), "col": {k: round(v, 3) for k, v in sc.disp.items() if v > 0.001}, "steps": sc.t, "sw": sw, "trig": trig, "order": [g[0] for g in G],
                 "rest": [round(float(np.linalg.norm((np.asarray(sc.o[g[0] + "_pos"]) - np.asarray(sc.env.sim.data.get_site_xpos(g[1])))[:2])), 3) for g in G]}
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush(); print(json.dumps(r, ensure_ascii=False), flush=True)
print("TWO_DONE")
