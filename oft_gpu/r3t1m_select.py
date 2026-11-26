#!/usr/bin/env python3
"""10/30 r3t1m(T1 の全手本を π に覚えさせる)の物差し。records/2026-10-30/r3x.md。

T1(背景・照明)の全 2,218 課題から固定の乱数で 400 課題を選ぶ(学習した課題も手本の無い穴もそのままの割合で入る
= 採点の課題が母集団から出るときの見積もり)。$P/<tag>_memE.txt に書く(r3_pi.sh の memE/memG などが読む)。
usage: r3t1m_select.py <tc.json> <$P> [--tag r3t1m] [--n 400]
"""
import argparse
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("tc"); ap.add_argument("p")
ap.add_argument("--tag", default="r3t1m"); ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=20261030)
ap.add_argument("--cats", default="Background Textures,Light Conditions", help="T2 なら 'Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'")
a = ap.parse_args()
T1 = tuple(c.strip() for c in a.cats.split(","))
xs = sorted(r["name"] for rows in json.load(open(a.tc)).values() for r in rows if r["category"] in T1)
random.Random(a.seed).shuffle(xs)
pick = xs[:a.n]
out = Path(a.p) / f"{a.tag}_memE.txt"
out.write_text("\n".join(pick) + "\n")
print(f"{a.cats}: {len(xs)} 課題から {len(pick)} → {out}")
