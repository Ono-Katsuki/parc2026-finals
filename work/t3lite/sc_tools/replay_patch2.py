p = "work/eval_t3_policy.py"; s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:60]); s = s.replace(a, b)
rep('''_rp = {"d": {n: [] for n in init}, "ee": 0.0, "con": {}, "op": [], "gw": []}''',
    '''_rp = {"d": {n: [] for n in init}, "ee": 0.0, "con": {}, "op": [], "gw": []}; _oi0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] in ooi}; _rp["o"] = {n: [] for n in _oi0}''')
rep('''                    _rp["ee"] = max(''', '''                    for n, p0 in _oi0.items(): _rp["o"][n].append(float(np.sum(np.abs(np.asarray(obs[n + "_pos"]) - p0))))
                    _rp["ee"] = max(''')
rep('''"con": _rp["con"], "ooi": sorted(ooi),''', '''"con": _rp["con"], "ooi": sorted(ooi), "oser": {n: [round(x, 5) for x in v] for n, v in _rp["o"].items()},''')
rep('''                            for n in init:
                                if _x.startswith(n) and not _y.startswith(n): _rp["con"].setdefault(f"{n}|{_y}", st)''', '''                            for n in list(init) + list(_oi0):
                                if _x.startswith(n) and not _y.startswith(n): _rp["con"].setdefault(f"{n}|{_y}", st)''')
open(p, "w").write(s); compile(s, p, "exec"); print("ok")
