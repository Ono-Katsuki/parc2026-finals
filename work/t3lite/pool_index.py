#!/usr/bin/env python3
"""★ 11/07 手持ちの全プールを走査(ユーザーの指示)。1 本ごとに指が閉じて持ち上げた位置 = 掴む位置、離した位置 = 置く位置を後付けのラベルにする。u55 の課題は物差しのため別印。
   usage: pool_index.py OUT.jsonl"""
import glob, json, os, re, sys, zipfile
from multiprocessing import Pool
import numpy as np
U55 = {p[:-5] for p in os.listdir("work/t3_u55") if p.endswith(".bddl")}
def label(st, ac):
    g = ac[:, 6]; n = len(g); cl = np.where((g[1:] > 0) & (g[:-1] <= 0))[0] + 1   # 閉じ始め
    if len(cl) == 0: return None
    i = int(cl[0]); pick = st[i, :3]; op = np.where((g[i + 1:] < 0))[0]; j = i + 1 + int(op[0]) if len(op) else None
    return dict(i=i, j=j, n=n, pick=[round(float(x), 4) for x in pick], place=None if j is None else [round(float(x), 4) for x in st[j, :3]], z_lift=round(float(st[i:, 2].max() - pick[2]), 3))
def one(f):
    out = []
    try:
        z = np.load(f, allow_pickle=True); fl = set(z.files)
        if "meta" not in fl: return [dict(file=f, err="nometa", keys=sorted(fl)[:6])]
        m = json.loads(str(z["meta"])); k = 0; task = m.get("task") or m.get("task_name") or os.path.basename(f); ins = m.get("instruction") or m.get("language") or m.get("lang") or ""
        while f"state_{k}" in fl:
            l = label(z[f"state_{k}"], z[f"action_{k}"])
            out.append(dict(file=f, ep=k, task=task, ins=ins, u55=any(u[2:] in os.path.basename(f) or u[2:] in str(task) for u in U55), **(l or dict(n=len(z[f"state_{k}"]), nolabel=1)))); k += 1
        if not out: return [dict(file=f, err="noep", keys=sorted(fl)[:8])]
    except Exception as e: return [dict(file=f, err=type(e).__name__ + str(e)[:80])]
    return out
if __name__ == "__main__":
    fs = sorted(f for d in glob.glob("work/*") if os.path.isdir(d) and ("pool" in d or "data_" in d or "t3" in d) for f in glob.glob(d + "/**/*.npz", recursive=True)) + sorted(glob.glob("work/hf_stage/pools/**/*.npz", recursive=True)); print("ファイル", len(fs), flush=True)
    n = 0
    with Pool(4) as p, open(sys.argv[1], "w") as o:
        for r in p.imap_unordered(one, fs, 32):
            for x in r: o.write(json.dumps(x, ensure_ascii=False) + "\n"); n += 1
    print("POOL_INDEX_DONE", n)
