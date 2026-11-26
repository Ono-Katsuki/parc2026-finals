#!/usr/bin/env python3
"""★ 11/20 全負けの本(全重ねでどの版でも落ちる本)が、なぜ物に届かないかを 1 本ずつ分ける(測定専用)。
   usage: alose_why.py <条件(c951|u951)> <読む版(例 kh)> [置き場=/root/sim/out] [除く版,…]
   材料: <版>_<条件>_{0,1}.json(結末)・.xlog(頭の入力 x を毎 step)・.xlog.ans(Qwen の答え・逆投影の行列)・_gt/*.npz(本当の位置・画素)。
   頭の入力 x: 8-10 r0(補正器が読んだ 物 − 手)・23-25 掴む点の見当 − 手。見当は聞き直しなしなら動かない → 手(t) = 見当 − x[23:26](t)、本当の 物 − 手 = w − 手(t)。
   列: 最初の点のずれ(全部/画素/視点の網/高さ)・手が見当へ寄った最小・本当の物へ寄った最小(記録の ee_to_obj_min と並べる)・補正器の読みのずれ(t=0 / 最接近の時 / 中央)・閉じた回数。"""
import sys, json, glob, re, os, collections, numpy as np
cond, ver = sys.argv[1:3]; D = sys.argv[3] if len(sys.argv) > 3 else "/root/sim/out"; SKIP = set((sys.argv[4] if len(sys.argv) > 4 else "khy,khsmoke").split(",")); W = H = 128
ok = lambda r: bool(r["done"] and not r["collided"])
def rows_(n, k):
    J = json.load(open(f"{D}/{n}_{k}.json")); return [r for r in (J if isinstance(J, list) else J.get("rows", J.get("episodes"))) if isinstance(r, dict) and "task" in r]
V = sorted({re.sub(r"_[01]\.json$", "", os.path.basename(f))[:-len(cond) - 1] for f in glob.glob(f"{D}/*_{cond}_?.json")} - SKIP)
S = collections.Counter(); N = collections.Counter()
for v in V:
    for k in (0, 1):
        for r in rows_(f"{v}_{cond}", k): N[(r["task"], r["ep"])] += 1; S[(r["task"], r["ep"])] += ok(r)
def px(key, ans):
    m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans or "")
    if not m: return None
    c_, r_, z_ = [float(m.group(i)) for i in (1, 2, 3)]; return W - 1 - c_ / 1000 * W, r_ / 1000 * H, z_ / 1000
def back(CM, u, v, z):
    Am = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); b = -np.array([(CM[0,2]-u*CM[2,2])*z+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z+CM[1,3]-v*CM[2,3]])
    try: return np.linalg.solve(Am, b)
    except np.linalg.LinAlgError: return np.array([9., 9.])
out = []
for k in (0, 1):
    ra = rows_(f"{ver}_{cond}", k); an = [a for a in map(json.loads, open(f"{D}/{ver}_{cond}_{k}.xlog.ans")) if not a["req"]][-len(ra):]; sg, cur = [], []
    for l in open(f"{D}/{ver}_{cond}_{k}.xlog"):
        j = json.loads(l)
        if "reset" in j:
            if cur: sg.append(cur); cur = []
        elif "x" in j: cur.append(j)
    if cur: sg.append(cur)
    assert len(an) == len(ra) == len(sg), (len(an), len(ra), len(sg))
    for a, r, s in zip(an, ra, sg):
        key = (r["task"], r["ep"]); f = f"{D}/{ver}_{cond}_{k}_gt/{r['task'][:120]}_ep{r['ep']}.npz"
        if not os.path.exists(f): continue
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); CM = np.array(a["cm"]); w = np.asarray(m["world"]["obj"]); vt, ut = m["pix_rowcol"]["obj"]; q = px("pick", a["ans0"])
        if q is None: continue
        est = np.r_[back(CM, *q), q[2]]; X = np.array([j["x"] for j in s]); g = np.array([j["g"] for j in s])
        hand = est[None] - X[:, 23:26]; tr = w[None] - hand; e = X[:, 8:11] - tr; d = np.linalg.norm(tr[:, :2], axis=1); i = int(d.argmin())
        o = dict(key=key, ok=ok(r), alose=S[key] == 0, awin=S[key] == N[key], lift=(r.get("obj_lift_max") or 0) * 100, eemin=(r.get("ee_to_obj_min") or 0) * 100, steps=r["steps"], done=bool(r["done"]), col=bool(r["collided"]),
                 tot=float(np.linalg.norm(est[:2] - w[:2])) * 100, pix=float(np.linalg.norm(back(CM, q[0], q[1], w[2]) - back(CM, ut, vt, w[2]))) * 100, cam=float(np.linalg.norm(back(CM, ut, vt, w[2]) - w[:2])) * 100, dz=(q[2] - w[2]) * 100, edge=ut in (0, W - 1) or vt in (0, H - 1),
                 toest=float(np.linalg.norm(X[:, 23:25], axis=1).min()) * 100, dmin=float(d.min()) * 100, d0=float(d[0]) * 100, e0=float(np.linalg.norm(e[0, :2])) * 100, ei=float(np.linalg.norm(e[i, :2])) * 100, em=float(np.median(np.linalg.norm(e[:, :2], axis=1))) * 100, ezi=float(e[i, 2]) * 100,
                 r0min=float(np.linalg.norm(X[:, 8:10], axis=1).min()) * 100, ncl=int(((g[1:] > 0) & (g[:-1] <= 0)).sum()), cond=r.get("cond", ""))
        out.append(o)
def show(name, rs):
    if not rs: return
    g = lambda n: np.array([o[n] for o in rs]); print(f"{name} {len(rs)} 本: 最初の点 中央 {np.median(g('tot')):.1f}cm(6cm 超 {(g('tot') > 6).sum()}・画素 6cm 超 {(g('pix') > 6).sum()}・網 6cm 超 {(g('cam') > 6).sum()})| 補正器のずれ t=0 中央 {np.median(g('e0')):.1f}・最接近の時 {np.median(g('ei')):.1f}(6cm 超 {(g('ei') > 6).sum()})・全 step の中央 {np.median(g('em')):.1f} | 本当の物へ最小 中央 {np.median(g('dmin')):.1f}cm・補正器が読んだ最小 {np.median(g('r0min')):.1f}cm")
show("全勝の本", [o for o in out if o["awin"]]); show("割れの本", [o for o in out if not o["awin"] and not o["alose"]]); show("全負けの本", [o for o in out if o["alose"]]); show("全負け・持ち上がらず", [o for o in out if o["alose"] and o["lift"] < 2])
print("\n== 全負けの本(" + ver + ")")
for o in out:
    if not o["alose"]: continue
    print(f"  {o['key'][0][:56]:56s} ep{o['key'][1]} 上 {o['lift']:4.1f} {'done' if o['done'] else '300 '}{'衝' if o['col'] else ' '} | 最初の点 全 {o['tot']:4.1f} 画素 {o['pix']:4.1f} 網 {o['cam']:4.1f} 高 {o['dz']:+5.1f}{' 端' if o['edge'] else ''} | 手→見当 最小 {o['toest']:4.1f} | 本当の物へ 始 {o['d0']:4.1f} 最小 {o['dmin']:4.1f}(記録 {o['eemin']:4.1f}) | 補正器のずれ t0 {o['e0']:4.1f} 最接近 {o['ei']:4.1f} 高 {o['ezi']:+5.1f} 中央 {o['em']:4.1f} 読んだ最小 {o['r0min']:4.1f} | 閉 {o['ncl']} | {o['cond'][-22:]}")
# ★ 追記: 補正器の高さの読みのずれ(本当の高さとの差)。手が物の真上 6cm 以内にいる step の中央値で比べる(最接近の 1 点より安定)。
print("\n== 補正器の高さのずれ(手が物から水平 6cm 以内の step の中央、cm)。柄を掴む型は除く")
def zrow(o): return o.get("zn")
for k in (0, 1):
    ra = rows_(f"{ver}_{cond}", k); an = [a for a in map(json.loads, open(f"{D}/{ver}_{cond}_{k}.xlog.ans")) if not a["req"]][-len(ra):]; sg, cur = [], []
    for l in open(f"{D}/{ver}_{cond}_{k}.xlog"):
        j = json.loads(l)
        if "reset" in j:
            if cur: sg.append(cur); cur = []
        elif "x" in j: cur.append(j)
    if cur: sg.append(cur)
    for a, r, s in zip(an, ra, sg):
        f = f"{D}/{ver}_{cond}_{k}_gt/{r['task'][:120]}_ep{r['ep']}.npz"
        if not os.path.exists(f): continue
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); CM = np.array(a["cm"]); w = np.asarray(m["world"]["obj"]); q = px("pick", a["ans0"])
        if q is None: continue
        est = np.r_[back(CM, *q), q[2]]; X = np.array([j["x"] for j in s]); tr = w[None] - (est[None] - X[:, 23:26]); e = X[:, 8:11] - tr; d = np.linalg.norm(tr[:, :2], axis=1); nr = (d < .06) & (X[:, 39] < .5)
        for o in out:
            if o["key"] == (r["task"], r["ep"]): o["zn"] = float(np.median(e[nr, 2])) * 100 if nr.sum() >= 3 else None; o["zs"] = float(np.std(e[nr, 2])) * 100 if nr.sum() >= 3 else None; o["nn"] = int(nr.sum()); o["z0"] = float(e[0, 2]) * 100; o["fp"] = "frying" in r["task"]
for name, rs in (("全勝", [o for o in out if o["awin"]]), ("割れ・成功", [o for o in out if not o["awin"] and not o["alose"] and o["ok"]]), ("割れ・失敗", [o for o in out if not o["awin"] and not o["alose"] and not o["ok"]]), ("全負け・持ち上がらず", [o for o in out if o["alose"] and o["lift"] < 2]), ("全負け・持ち上げた", [o for o in out if o["alose"] and o["lift"] >= 2])):
    z = np.array([o["zn"] for o in rs if o.get("zn") is not None and not o.get("fp")]); nn = sum(1 for o in rs if o.get("zn") is None and not o.get("fp"))
    if len(z): print(f"  {name:12s} {len(z)} 本(真上に来ない {nn}): |ずれ| 中央 {np.median(np.abs(z)):.1f}  1.5cm 超 {(np.abs(z) > 1.5).sum()}  値 " + " ".join(f"{v:+.1f}" for v in sorted(z)))
# ★ 追記 2: 補正器の高さを最初の点(Qwen)の高さの ±ZC に収めたら、高さのずれはどうなるか(机上)。ZC=0 は最初の点の高さそのまま。
print("\n== 高さを最初の点の ±ZC に収めたときの |ずれ| 1.5cm 超の本数(机上。柄を掴む型は除く・真上に来た本だけ)")
for name, rs in (("全勝", [o for o in out if o["awin"]]), ("割れ", [o for o in out if not o["awin"] and not o["alose"]]), ("全負け・持ち上がらず", [o for o in out if o["alose"] and o["lift"] < 2]), ("全負け・持ち上げた", [o for o in out if o["alose"] and o["lift"] >= 2])):
    rs = [o for o in rs if o.get("zn") is not None and not o.get("fp")]
    if not rs: continue
    dz = np.array([o["dz"] for o in rs]); zn = np.array([o["zn"] for o in rs]); line = f"  {name:12s} {len(rs)} 本: 最初の点の高さ |ずれ| 中央 {np.median(np.abs(dz)):.1f} 1.5 超 {(np.abs(dz) > 1.5).sum()} | 補正器のまま {(np.abs(zn) > 1.5).sum()}"
    for zc in (0, .5, 1, 2): c = dz + np.clip(zn - dz, -zc, zc); line += f" | ±{zc} → {(np.abs(c) > 1.5).sum()}"
    print(line)
print("  全負け・持ち上がらずの本ごと(最初の点の高さ / 補正器の高さ): " + "  ".join(f"{o['key'][0].split('_put_')[-1][:22]}ep{o['key'][1]} {o['dz']:+.1f}/{o['zn']:+.1f}" for o in out if o["alose"] and o["lift"] < 2 and o.get("zn") is not None and not o.get("fp")))
