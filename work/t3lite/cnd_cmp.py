# 摂動つき通し(cnd)の途中経過を、素(tjd)の同じ課題までと対で比べる。usage: cnd_cmp.py <gh|u40>
import json, re, sys
s = sys.argv[1]; T = [0, 0, 0, 0]
for k in (0, 1):
    L = open(f"work/t3lite/fxh/cnd_{s}_{k}.log", errors="ignore").read()
    m = re.findall(r"\[(\d+)/(\d+)\] (\S+) 累計 (\d+)/(\d+)", L)
    if not m: continue
    n = int(m[-1][0]); ok = int(m[-1][3]); tot = int(m[-1][4])
    B = json.load(open(f"work/t3lite/fxh/tjd_{s}_{k}.json")); names = []
    for r in B:
        if r["task"] not in names: names.append(r["task"])
    base = sum(1 for r in B if r["task"] in names[:n] and r["done"] and not r["collided"])
    print(f"分割{k}: {n}/{m[-1][1]} 課題まで 摂動 {ok}/{tot} ・ 素 {base}/{2*n}"); T[0] += ok; T[1] += tot; T[2] += base; T[3] += 2 * n
print(f"計 摂動 {T[0]}/{T[1]} ・ 素 {T[2]}/{T[3]}")
