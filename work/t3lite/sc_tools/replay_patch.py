#!/usr/bin/env python3
"""eval_t3_policy.py に「記録済みの行動列を流し直す」測定専用の枝を足す(PARC_T3_REPLAY が無ければ今までと同じ動き)。"""
p = "work/eval_t3_policy.py"; s = open(p).read(); assert "PARC_T3_REPLAY" not in s
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:60]); s = s.replace(a, b)
rep('TRAJ_DIR = os.environ.get("PARC_T3_TRAJ", "")\n', '''TRAJ_DIR = os.environ.get("PARC_T3_TRAJ", "")
REPLAY = os.environ.get("PARC_T3_REPLAY", "")   # ★ 11/22 測定専用: 記録済みの軌跡(PARC_T3_TRAJ の置き場)の行動列を方策の代わりに流し直し、関心物でない物の動き(衝突の判定の量)と接触を step ごとに PARC_T3_REPLAY_OUT(jsonl)へ残す。サーバは要らない。条件の乱数を揃えるため、元の通しと同じ引数で呼ぶ


class _Replay:
    def __init__(s, d): s.d = Path(d); s.A = None; s.i = 0
    def set(s, stem, ep):
        p = s.d / f"{stem[:120]}_ep{ep}.npz"; s.A = np.load(p, allow_pickle=True)["traj"] if p.exists() else None; s.i = 0
    def reset(s, **k): s.i = 0
    def get_action(s, o):
        a = s.A[min(s.i, len(s.A) - 1), 14:21] if s.A is not None else np.r_[np.zeros(6), -1.0]; s.i += 1; return np.asarray(a, np.float64)
''')
rep('    pol = RemotePolicy(server_url=a.server_url, timeout_sec=180)\n', '    pol = _Replay(REPLAY) if REPLAY else RemotePolicy(server_url=a.server_url, timeout_sec=180)\n')
rep('            pol.reset(instruction=lang, seed=42 + ep)\n', '''            if REPLAY: pol.set(bp.stem, ep); _rp = {"d": {n: [] for n in init}, "ee": 0.0, "con": {}, "op": [], "gw": []}
            pol.reset(instruction=lang, seed=42 + ep)
''')
rep('            for st in range(a.max_steps):\n                _o = _obs_noise(obs)\n', '''            for st in range(a.max_steps):
                if REPLAY and (pol.A is None or st >= len(pol.A)): st -= 1; break
                _o = _obs_noise(obs)
''')
rep('                if done: break\n', '''                if REPLAY:
                    for n, p0 in init.items():
                        c = obs.get(n + "_pos"); _rp["d"][n].append(0.0 if c is None else float(np.sum(np.abs(np.asarray(c) - p0))))
                    _rp["ee"] = max(_rp["ee"], float(np.abs(np.asarray(obs["robot0_eef_pos"]) - pol.A[st, :3]).max()))
                    _rp["op"].append([round(float(v), 4) for v in op]); _rp["gw"].append(round(float(obs["robot0_gripper_qpos"][0]), 4))
                    _mm = env.sim.model
                    for _ci in range(env.sim.data.ncon):
                        _c = env.sim.data.contact[_ci]; _b1 = _mm.body_id2name(_mm.geom_bodyid[_c.geom1]) or ""; _b2 = _mm.body_id2name(_mm.geom_bodyid[_c.geom2]) or ""
                        for _x, _y in ((_b1, _b2), (_b2, _b1)):
                            for n in init:
                                if _x.startswith(n) and not _y.startswith(n): _rp["con"].setdefault(f"{n}|{_y}", st)
                if done: break
''')
rep('            ok = bool(done) and not col\n', '''            if REPLAY and os.environ.get("PARC_T3_REPLAY_OUT") and pol.A is not None:
                _mt = json.loads(str(np.load(pol.d / f"{bp.stem[:120]}_ep{ep}.npz", allow_pickle=True)["meta"]))
                with open(os.environ["PARC_T3_REPLAY_OUT"], "a") as _rf:
                    _rf.write(json.dumps({"task": bp.stem, "ep": ep, "cond": vtag, "done": bool(done), "collided": bool(col), "steps": st + 1, "rec": _mt, "eef_err": _rp["ee"],
                                          "dmax": {n: (round(max(v), 5) if v else 0.0) for n, v in _rp["d"].items()}, "ser": {n: [round(x, 5) for x in v] for n, v in _rp["d"].items() if v and max(v) > 2e-4},
                                          "con": _rp["con"], "ooi": sorted(ooi), "obj": obj_name, "region": region, "tgt0": None if tgt is None else np.asarray(tgt, float).round(4).tolist(),
                                          "init": {n: np.asarray(p0, float).round(4).tolist() for n, p0 in init.items()}, "obj0": np.asarray(o0, float).round(4).tolist(), "op": _rp["op"], "gw": _rp["gw"]}, ensure_ascii=False) + "\\n")
            ok = bool(done) and not col
''')
open(p, "w").write(s); compile(s, p, "exec"); print("ok")
