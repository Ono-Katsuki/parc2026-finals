"""★ 11/11 alldbg(提出サーバ + 毎 step の感じ取り)の記録を物の種類ごとにまとめる(測定専用)。
   usage: dbg_all.py work/t3lite/dbg_gtrh   → 種類ごとの: t0 の誤差(Qwen の見当 / 感じ取り)、手が物の 15cm 以内・指が開いている間の誤差、最初に閉じた瞬間の誤差と手−物"""
import json, sys, re, numpy as np, collections
S = sys.argv[1]
def split(rows):
    eps = []
    for r in rows:
        if r["t"] == 0: eps.append([])
        eps[-1].append(r)
    return eps
T = split([json.loads(l) for l in open(S + "/trace.jsonl")]); E = split([json.loads(l) for l in open(S + "/sense.jsonl")])
try: res = {(r["task"], r["ep"]): r for r in json.load(open(S + "/e2e.json"))}
except Exception: res = {}
fam = lambda n: next((k for k in ("bowl", "mug", "book", "pan", "butter", "pudding", "cheese", "soup", "sauce", "moka", "ketchup", "milk", "juice", "dressing", "wine", "bottle") if k in n), n)
G = collections.defaultdict(list); rows = []
for a, b in zip(T, E):
    off = len(a) - len(b); n = min(len(b), len(a) - off)
    if n < 2: continue
    O = np.array([a[i + off]["obj"] for i in range(n)]); H = np.array([b[i]["oh"] for i in range(n)]); Ee = np.array([b[i]["e"] for i in range(n)]); W = np.array([b[i]["w"] for i in range(n)]); ga = np.array([a[i + off]["grip_act"] for i in range(n)])
    d = H - O; dxy = np.linalg.norm(d[:, :2], axis=1); hxy = np.linalg.norm((Ee - O)[:, :2], axis=1); lift = O[:, 2] - O[0, 2]
    pr = np.array(b[0]["prior"]); k = (a[0]["task"], a[0]["ep"]); r = res.get(k, {})
    nearm = (hxy < .15) & (W > .036) & (lift < .01); ic = int(np.argmax(ga > 0)) if (ga > 0).any() else None
    row = dict(task=k[0], ep=k[1], fam=fam(a[0]["obj_name"]), ok=bool(r.get("done") and not r.get("collided")) if r else None, lift=float(lift.max()), q=float(np.linalg.norm((pr[:3] - O[0])[:2])), t0=float(dxy[0]), t0z=float(d[0, 2]),
               nr=float(np.median(dxy[nearm])) if nearm.any() else None, nrz=float(np.median(d[nearm, 2])) if nearm.any() else None,
               c=float(dxy[ic]) if ic is not None else None, cz=float(d[ic, 2]) if ic is not None else None, ch=float(hxy[ic]) if ic is not None else None, chz=float((Ee - O)[ic, 2]) if ic is not None else None, steps=len(a))
    rows.append(row); G[row["fam"]].append(row)
md = lambda v: "  - " if not len(v) else f"{np.median(v) * 100:4.1f}"
print(f"{len(rows)} 本。誤差は cm・中央値(水平 / 高さ)")
print("種類      本 成功 持上 | Qwen 水平 | t0 感じ 水平 z | 近く(15cm 内・開) 水平 z | 最初に閉じた瞬間 感じ 水平 z / 手−物 水平 z")
for f, R in sorted(G.items(), key=lambda kv: -len(kv[1])):
    g = lambda k: [r[k] for r in R if r[k] is not None]
    print(f"{f:9s} {len(R):2d} {sum(bool(r['ok']) for r in R):3d} {sum(r['lift'] > .03 for r in R):4d} | {md(g('q'))} | {md(g('t0'))} {md(g('t0z'))} | {md(g('nr'))} {md(g('nrz'))} | {md(g('c'))} {md(g('cz'))} / {md(g('ch'))} {md(g('chz'))}")
for nm, sel in (("成功", [r for r in rows if r["ok"]]), ("失敗(持ち上げ無し)", [r for r in rows if r["ok"] is False and r["lift"] <= .03]), ("失敗(持ち上げ有り)", [r for r in rows if r["ok"] is False and r["lift"] > .03])):
    g = lambda k: [r[k] for r in sel if r[k] is not None]
    print(f"{nm} {len(sel)} 本: Qwen {md(g('q'))} t0 {md(g('t0'))} 近く 水平 {md(g('nr'))} z {md(g('nrz'))} 閉じた瞬間 水平 {md(g('c'))} z {md(g('cz'))}")
json.dump(rows, open(S + "/dbg_all.json", "w"), ensure_ascii=False)
