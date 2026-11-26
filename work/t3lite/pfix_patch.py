#!/usr/bin/env python3
"""★ 11/20 測定専用の写し work/t3sub_s6k に T3_PFIX を足す(提出には入れない): 最初のコマの点(掴む点・置く点 = 世界座標)を、摂動なしの回の同じ本の記録(T3_GLOG)に差し替える。
   全重ねの残り(掴み方を直しても 34 vs 摂動なし 54)が「最初の絵の点(Qwen + 視点の網)」か「その後(補正器)」かを分ける上限の測定。"""
p = "work/t3sub_s6k/policy_server.py"; s = open(p).read()
a = "            except FutureTimeout: return np.array([0, 0, 0, 0, 0, 0, -1], np.float32)\n"
b = a + ('            if __import__("os").environ.get("T3_PFIX") and not self.nrq:   # ★ 11/20 測定専用(上限): 最初のコマの点を 摂動なしの回の同じ本の記録に差し替える。提出には入れない\n'
         '                _Pf = globals().setdefault("_PFIX", {"n": 0, "L": [g for g in map(__import__("json").loads, open(__import__("os").environ["T3_PFIX"])) if g["nrq"] == 0]}); _p = _Pf["L"][_Pf["n"]]; _Pf["n"] += 1\n'
         '                if _p["pk"] is not None: pk = np.asarray(_p["pk"], np.float64); pl = None if _p["pl"] is None else np.asarray(_p["pl"], np.float64)\n')
assert s.count(a) == 1 and "T3_PFIX" not in s; open(p, "w").write(s.replace(a, b)); print("patched")
