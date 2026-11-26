import sys
p = "work/eval_t3_policy_rdbg.py"; s = open(p).read()
assert "PARC_T3_RAY" not in s
a = '                    _rd = os.environ.get("PARC_T3_RDBG", "")'; assert s.count(a) == 1
blk = '''                    if os.environ.get("PARC_T3_RAY"):   # 測定専用(11/22): 指の閉じる線の上で、物の壁が手の中心からどこにあるか(光線で実物の形から)。開いた指で物の近くにいる step だけ
                        import mujoco as _mj
                        from scipy.spatial.transform import Rotation as _Rt2
                        _M = env.sim.model._model; _D = env.sim.data._data
                        _e2 = np.asarray(obs["robot0_eef_pos"], np.float64); _g0 = float(obs["robot0_gripper_qpos"][0])
                        if _g0 > .03 and np.linalg.norm(_e2[:2] - op[:2]) < .09 and abs(_e2[2] - op[2]) < .25:
                            _R2 = _Rt2.from_quat(np.asarray(obs["robot0_eef_quat"], np.float64)); _u = _R2.apply([0, 1.0, 0]); _w = _R2.apply([1.0, 0, 0])
                            if _u[:2] @ (_e2[:2] - np.asarray(op[:2], np.float64)) < 0: _u = -_u   # 外向き(物の中心 → 手)
                            _gs = [g for g in range(_M.ngeom) if (_M.body(int(_M.geom_bodyid[g])).name or "").startswith(obj_name) and _M.geom_contype[g] + _M.geom_conaffinity[g] > 0]
                            def _ray(pp, vv):
                                bd = -1.0
                                for g in _gs:
                                    dd = _mj.mj_rayMesh(_M, _D, g, pp, vv, None) if _M.geom_type[g] == _mj.mjtGeom.mjGEOM_MESH else _mj.mju_rayGeom(_D.geom_xpos[g], _D.geom_xmat[g], _M.geom_size[g], pp, vv, int(_M.geom_type[g]), None)
                                    if dd >= 0 and (bd < 0 or dd < bd): bd = dd
                                return bd
                            _di, _do = [], []
                            for _s in (-.007, 0.0, .007):
                                for _h in (-.010, -.005, 0.0):
                                    _p0 = _e2 + _s * _w + np.array([0, 0, _h])
                                    _a = _ray(_p0 + .045 * _u, -_u); _b = _ray(_p0 - .045 * _u, _u)
                                    if 0 <= _a < .09: _do.append(_a)
                                    if 0 <= _b < .09: _di.append(_b)
                            _rp.setdefault("ray", []).append([st, round(1000 * min(_di), 2) if _di else -1, round(1000 * min(_do), 2) if _do else -1, round(float(np.degrees(np.arctan2(_u[1], _u[0]))), 1)])
'''
s = s.replace(a, blk + a)
b = '"g2": _rp.get("g2", [])}'; assert s.count(b) == 1
s = s.replace(b, '"g2": _rp.get("g2", []), "ray": _rp.get("ray", [])}')
open(p, "w").write(s); compile(s, p, "exec"); print("ok")
