"""10/20 診断用(scratchpad から移した)。使い方: PYTHONPATH=LIBERO-plus:repo venv/bin/python work/teacher/probe_hit.py <課題>:<init 番号> ...(PROBE_TASKS・PROBE_INIT・PROBE_CAND・PROBE_IMG)。「移動で接触」「区間で接触」の中身: teacher_x の run_task をそのまま使い、env.step を包んで、対象外の物が初めて 1mm 動いた step の
区間(rec のラベル)・手先の位置・その物に触れている geom(腕のリンク・指・持っている物・他)を記録する。候補ごとに最初の 1 回だけ。"""
import sys, json, random, os, re, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, "work/teacher")
import teacher_x as TX
import torch
sys.path.insert(0, str(TX.FIN))
from compe.t3.register import _install_table_contact_guard
_install_table_contact_guard(); sys.path.remove(str(TX.FIN))
cap = {}
_p0 = TX.nonint_p0
def p0w(obs, interest):
    p = _p0(obs, interest); cap["p0"] = {k: np.array(v, np.float64) for k, v in p.items()}; return p
TX.nonint_p0 = p0w
_rt = TX.run_task
tasks = Path(os.environ.get("PROBE_TASKS", "work/t3_train")); meta = json.loads((tasks / "BENCH.json").read_text())
for name, j in [(s.split(":")[0], int(s.split(":")[1])) for s in sys.argv[1:]]:
    src = meta[name]["source"]; scene = TX.SCENE.match(src).group(1); lib = TX.load_scene_lib(scene)
    bddl = tasks / f"{name}.bddl"
    interest = set(re.search(r"\(:obj_of_interest(.*?)\)", bddl.read_text(), re.S).group(1).split())
    ip = Path(os.environ.get("PROBE_INIT", "work/t3_u55_train_init")) / f"{name}.pruned_init"
    inits = [np.asarray(x, np.float64) for x in torch.load(ip, weights_only=False)] if ip.exists() else (TX.end_states(src) if name[0] in "AE" else [])
    env = TX.make_env(bddl); gs = TX.goal_states(env)
    if not inits:
        env.seed(1000 * 0 + 10 * j)   # D 型は teacher_x と同じく bddl から配置を引く(種 0)
    env.reset()
    if inits:
        env.sim.set_state_from_flattened(inits[j]); env.sim.forward()
    dim = env.robots[0].action_dim
    for _ in range(10):
        obs, _, _, _ = env.step(np.zeros(dim))
    inner = env.env if hasattr(env, "env") else env
    m = env.sim.model; d = env.sim.data
    gname = lambda g: m.geom_id2name(g) or f"geom{g}"
    bname = lambda g: m.body_id2name(m.geom_bodyid[g]) or "?"
    hits = []; seen = set(); stepn = [0]; recref = {}
    _step = env.step
    def step(a):
        out = _step(a); stepn[0] += 1
        o = out[0]; p0 = cap.get("p0", {})
        for k, v in p0.items():
            c = o.get(k + "_pos")
            if c is None: continue
            dd = float(np.sum(np.abs(np.asarray(c) - v)))
            key = (k, len(hits_cand))
            if dd > 0.001 and key not in seen:
                seen.add(key)
                who = collections.Counter()
                for i in range(d.ncon):
                    cn = d.contact[i]; b1, b2 = bname(cn.geom1), bname(cn.geom2)
                    if b1.startswith(k) and not b2.startswith(k): who[b2] += 1
                    elif b2.startswith(k) and not b1.startswith(k): who[b1] += 1
                rr = recref.get("rec"); lab = rr.seg[-1] if rr is not None and rr.seg else "?"
                into = 0
                if rr is not None:
                    for x in reversed(rr.seg):
                        if x != lab: break
                        into += 1
                hits.append({"cand": len(hits_cand), "step": stepn[0], "obj": k, "mm": round(dd * 1000, 1), "phase": lab, "into": into,
                             "eef": np.round(np.asarray(o["robot0_eef_pos"]), 3).tolist(), "objz": round(float(np.asarray(o[k + "_pos"])[2]), 3), "touch": dict(who)})
                if os.environ.get("PROBE_IMG") and len(hits) <= 2:
                    from PIL import Image
                    im = np.asarray(o["agentview_image"])[::-1]
                    Image.fromarray(im).resize((384, 384)).save(f"{os.environ['PROBE_IMG']}/{name[:40]}_c{len(hits_cand)}_{k}.png")
        return out
    env.step = step
    hits_cand = []
    _snap_restore = TX.Snap.restore
    def restore(self):   # 候補ごとに snapshot へ戻る = 新しい候補の始まり
        hits_cand.append(1); return _snap_restore(self)
    TX.Snap.restore = restore
    _Rec = TX.Rec
    class Rec2(_Rec):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); recref["rec"] = self
    TX.Rec = Rec2
    ok, rec, why, log = TX.run_task(env, obs, dim, gs, interest, lib, int(os.environ.get('PROBE_CAND', '8')), random.Random(0))
    TX.Snap.restore = _snap_restore; TX.Rec = _Rec
    print(f"\n== {name} init {j}: {'成功' if ok else '失敗'} {why} | {len(rec.acts)} step | 対象 {sorted(interest)} | {log}")
    for h in hits[:12]: print("   ", h)
    env.close()
