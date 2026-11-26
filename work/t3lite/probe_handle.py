#!/usr/bin/env python3
"""★ 11/10 夜 測定専用: 補正器(dref5+near5)が柄のある物でどこを指すか。手先を「Qwen の掴む点の真上」「本当の柄の真上」に置いたときの答えを、物の座標(x = 柄の向き)で出す。
usage: probe_handle.py 課題名の一部[,…] ep"""
import json, os, re, sys
from pathlib import Path
_av = sys.argv; sys.argv = [_av[0]]; sys.path.insert(0, "work/t3lite"); import mini3 as M3; M = M3.M; sys.argv = _av
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rt
M3.guard(); sn = M3.Sense("work/t3lite/refd/dref5.pt"); keys = _av[1].split(","); ep = int(_av[2])
QA = {(r["task"], r["ep"]): r for r in json.load(open("work/t3lite/ground811_u40.json"))}
v = lambda r, k: (lambda m: np.array([float(m.group(i)) / 1000 for i in (1, 2, 3)]) if m else None)(re.search(rf'"{k}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', r["ans"]))
for n in [l.strip() for l in open("work/evalcfg/t3_u40.txt") if any(k in l for k in keys)]:
    sc = M.Scene(Path("work/t3_u55") / f"{n}.bddl", torch.load(Path("work/t3_u55_init") / f"{n}.pruned_init", weights_only=False)); sc.reset(ep)
    r = QA[(n, ep)]; pk = v(r, "pick"); pl = v(r, "place"); prior = np.r_[pk, pl if pl is not None else pk]; Ro = Rt.from_quat(sc.o[sc.obj + "_quat"]); op = sc.op().copy(); hp = op + Ro.apply([0.14, 0, 0.03])
    loc = lambda p: np.round(Ro.inv().apply(p - op) * 100, 1)
    print(n[:66], "ep", ep, "| Qwen の点(物の座標 cm)", loc(pk), "本当の柄", loc(hp))
    def show(tag): r0, r1, lf = sn(sc.o, prior); print(f"  {tag}: 手先 {loc(sc.eef())} → 補正器の答え {loc(sc.eef() + r0)} 持ち上げ {lf:+.1f}")
    show("開始")
    for tag, tp in [("Qwen の点の 12cm 上", pk + [0, 0, .12]), ("柄の 12cm 上", hp + [0, 0, .12]), ("柄の 5cm 上", hp + [0, 0, .05])]:
        for _ in range(45): e = sc.eef(); sc.step(np.r_[np.clip((tp - e) * 8, -1, 1), 0, 0, 0, -1])
        show(tag)
    sc.env.close()
