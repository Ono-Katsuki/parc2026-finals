p = "work/eval_t3_policy.py"; s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
a = 'TRAJ_DIR = os.environ.get("PARC_T3_TRAJ", "")\n'
rep(a, a + 'GDUMP = os.environ.get("PARC_T3_GDUMP", "")   # ★ 11/20 測定専用: step ごとの本当の状態(目標の組ごとの 物−置き先の水平・高さ、手−物、指)。「終わり」の枝の正解づけ用(work/t3lite/xl_join.py)\n')
a = '            _tj = [] if TRAJ_DIR else None'
rep(a, '            _gd = [] if GDUMP else None\n' + a)
a = '                _o = _obs_noise(obs)\n'
rep(a, a + '''                if _gd is not None:   # 方策に渡す観測と同じ step の本当の状態
                    _ee = np.asarray(obs["robot0_eef_pos"], np.float64); _r = []
                    for _on, _rn in gm:
                        _po = obs.get(_on + "_pos")
                        try: _pt = np.asarray(env.sim.data.get_site_xpos(_rn), np.float64)
                        except Exception: _pt = obs.get(_rn + "_pos")
                        _r.append([9.0, 9.0, 9.0] if _po is None or _pt is None else [float(np.linalg.norm((np.asarray(_po) - _pt)[:2])), float(np.asarray(_po)[2] - np.asarray(_pt)[2]), float(np.linalg.norm(_ee - np.asarray(_po)))])
                    _gd.append((_r, float(obs["robot0_gripper_qpos"][0])))
''')
a = '            col = any(v > 0.001 for v in disp.values())\n'
rep(a, a + '''            if _gd is not None:
                Path(GDUMP).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(GDUMP) / f"{n_try:04d}.npz", P=np.asarray([g_[0] for g_ in _gd], np.float32).reshape(len(_gd), len(gm), 3), grip=np.asarray([g_[1] for g_ in _gd], np.float32),
                                    meta=json.dumps({"task": bp.stem, "ep": ep, "done": bool(done), "collided": bool(col), "steps": len(_gd), "pairs": gm}))
''')
open(p, "w").write(s); compile(s, p, "exec"); print("ok")
