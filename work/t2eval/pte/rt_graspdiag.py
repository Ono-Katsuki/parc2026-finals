#!/usr/bin/env python3
"""★ 11/22 作り直した手本(時間の付け直し + 均し)と元の手本を、掴む所・離す所の形で対に比べる(読むだけ)。
   見る項(最初に閉じる指令の step c・最初に開く指令の step r): 閉じる時の手先の速さ(cm/step)・閉じてから手先が 1cm 上がるまでの step(待ち)・
   上がり始めの指の幅 − 運ぶ間の最小の幅(mm。まだ閉じ切っていない量)・開く直前 5 step の手先の速さ・開いてから 1cm 上がるまでの step。
   usage: rt_graspdiag.py [take の json]   印 RT_GRASPDIAG_DONE"""
import json, sys, collections, re
import numpy as np
U = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "work/t2eval/pte/rt/t2L_takeUz.json")); O = "work/t12demo/t2/dgte_t2sm2/"
def f(p):
    z = np.load(p, allow_pickle=True); m = json.loads(str(z["meta"])); n = m["episodes"][0]["steps"]; s = z["state_0"][:n + 1]; a = z["action_0"][:n]
    g = np.sign(a[:, 6]); P = s[:, :3]; w = s[:, 7] - s[:, 8]; v = np.linalg.norm(np.diff(P, axis=0), axis=1) * 100
    cl = [i for i in range(1, len(g)) if g[i] > 0 and g[i - 1] <= 0]; op = [i for i in range(1, len(g)) if g[i] < 0 and g[i - 1] > 0]
    if not cl: return None
    c = cl[0]; r = next((i for i in op if i > c), None); e = r if r else len(g)
    up = next((i for i in range(c, e) if P[i, 2] > P[c, 2] + .01), None)
    if up is None: return None
    d = dict(n=n, vc=float(v[min(c, len(v) - 1)]), wait=up - c, wl=float((w[up] - w[up:e].min()) * 1000), ncl=len(cl))
    if r: d["vr"] = float(v[max(0, r - 5):r].mean()); u2 = next((i for i in range(r, len(P)) if P[i, 2] > P[r, 2] + .01), None); d["rw"] = (u2 - r) if u2 else float("nan")
    return d, m["task_id"]
R = []
for k, v in sorted(U.items()):
    a, b = f(O + k), f(v)
    if a and b: R.append((a[1], a[0], b[0]))
print(f"対 {len(R)} / {len(U)}")
def show(lab, X):
    if len(X) < 5: return
    s = f"  {lab[:44]:44s} n {len(X):4d}"
    for q in ("n", "vc", "wait", "wl", "vr", "rw"):
        o = np.nanmedian([x[1].get(q, np.nan) for x in X]); n = np.nanmedian([x[2].get(q, np.nan) for x in X]); s += f"  {q} {o:6.2f}→{n:6.2f}"
    print(s)
show("全部", R)
print(f"  待ちが 2 step 以下の本: 元 {sum(x[1]['wait'] <= 2 for x in R)} → 新 {sum(x[2]['wait'] <= 2 for x in R)}・閉じ切らずに上がる(> 2mm): 元 {sum(x[1]['wl'] > 2 for x in R)} → 新 {sum(x[2]['wl'] > 2 for x in R)}・閉じる時に 0.5cm/step より速い: 元 {sum(x[1]['vc'] > .5 for x in R)} → 新 {sum(x[2]['vc'] > .5 for x in R)}")
SUF = re.compile(r"_(view_\d|add_\d|level\d|moved|initstate_\d|noise_\d|light_\d|table_\d|tb_\d|language_|lan_\d|sample\d).*$"); F = collections.defaultdict(list)
for x in R: F[SUF.sub("", x[0])].append(x)
for k in sorted(F): show(k, F[k])
print("RT_GRASPDIAG_DONE")
