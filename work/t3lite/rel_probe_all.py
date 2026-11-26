"""★ 11/21 rel_probe.py(頭の「離す」面の机上の読み)を、置き場のある成功の本ぜんぶに当てる。掴み直しの無い本(閉じる → 開くが 1 回)だけ。
   下の切り(持っている間の物の高さの読みは ZL + FL 以上)を .03(いま)・.02・.01 に振り、机上の頭が最初に開く step を記録の離す step と比べる。
   見るもの: (1) .03 で記録を再現するか(机上の読みの確かさ) (2) 切りを下げると離すのが何 step 早まるか (3) 置き場から水平に 5cm 以上離れた所で開く本(早すぎる開き)が出ないか。
   記録の軌跡に沿った読みなので、開いた後の動きは分からない(本当の差は e2e の対で測る)。usage: rel_probe_all.py <run 名(fxh の下)>..."""
import json, sys, math, glob, collections, numpy as np, torch, torch.nn as nn
K = torch.load("work/t3sub_kzps/model_weights/head.pt", weights_only=False, map_location="cpu"); h = int(K["hidden"])
head = nn.Sequential(nn.Linear(int(K["d_in"]), h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 7)).eval(); head.load_state_dict(K["net"]); mu = torch.as_tensor(K["mu"]); sd = torch.as_tensor(K["sd"])
def rim_of(name):
    n = name.lower().replace("_", " "); obj = n.split("put the ")[-1].split(" on ")[0].split(" in ")[0] if "put the " in n else n.split("pick up the ")[-1].split(" and ")[0]
    r = (0.044, 0.139) if "red mug" in obj else (0.049, 0.103) if "yellow" in obj and "mug" in obj else (0.047, 0.110) if "mug" in obj else (0.040, 0.035) if "white bowl" in obj else (0.053, 0.052) if ("bowl" in obj or "plate" in obj) else None
    return obj, r
def probe(T, o0, tg, rim, FL, w=.004):
    P = T[:, :3]; Q = T[:, 3:7]; A = T[:, 14:21]; g = A[:, 6] > 0; c0 = int(np.argmax(g)); o1 = len(g) - int(np.argmax(g[::-1])); tg0 = min(c0 + 12, len(P) - 1)
    off = o0 - P[tg0]; ZL = float(o0[2]); bow = np.array([rim[0] / .05, rim[1] / .1] if rim else [0.0, 0.0], np.float32); X = []; M = []
    for t in range(tg0, min(o1 + 6, len(P))):
        e = P[t]; q = Q[t]; qw = float(np.clip(q[3], -1, 1)); den = math.sqrt(max(1 - qw * qw, 0)); aa = np.zeros(3) if den < 1e-8 else q[:3] * 2 * math.acos(qw) / den
        oh = e + off; oh[2] = max(oh[2], ZL + FL); r0 = oh - e; r1 = tg - e; dz = float(P[t][2] - P[t - 1][2])
        X.append(np.concatenate([np.r_[np.zeros(3), aa, [w, -w]], r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), o0 - e, tg - e,
                                 [ZL - e[2], 0.0, np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), 0.0, np.clip(dz * 1000, -1, 1)], bow, [1.0, 1.0, 1.0], np.zeros(4)]).astype(np.float32))
        M.append((t, float(np.linalg.norm((e + off - tg)[:2])), float((e + off - tg)[2])))
    with torch.no_grad(): Y = head((torch.as_tensor(np.array(X)) - mu) / sd).numpy()
    k = np.where(Y[:, 6] <= 0)[0]
    return o1, (M[k[0]] if len(k) else None)
rows = []; skip = collections.Counter()
for run in sys.argv[1:]:
    R = {(r["task"], r["ep"]): r for s in (0, 1) for r in json.load(open(f"work/t3lite/fxh/{run}_{s}.json"))}
    for f in sorted(glob.glob(f"work/t3lite/fxh/{run}_tj/*.npz")):
        name = f.split("/")[-1][:-4]; task, ep = name.rsplit("_ep", 1); r = R.get((task, int(ep)))
        if r is None or not (r["done"] and not r["collided"]): skip["失敗か結果なし"] += 1; continue
        if r.get("obj0") is None or r.get("tgt0") is None: skip["置き場なし"] += 1; continue
        T = np.load(f, allow_pickle=True)["traj"]; g = T[:, 20] > 0
        if int((np.diff(g.astype(int)) != 0).sum()) > 2 or not g.any(): skip["掴み直しあり"] += 1; continue
        obj, rim = rim_of(name); o0 = np.array(r["obj0"]); tg = np.array(r["tgt0"]); res = {}
        for FL in (.03, .02, .01): res[FL] = probe(T, o0, tg, rim, FL)
        rows.append((run, name, obj, rim is not None, r["steps"], float(o0[2] - tg[2]), res))
print(f"{len(rows)} 本(成功・置き場あり・掴み直しなし)  除いた本 {dict(skip)}")
def first(x): return x[1][0] if x[1] else None
ok3 = [r for r in rows if first(r[6][.03]) is not None and abs(first(r[6][.03]) - r[6][.03][0]) <= 5]
print(f"机上の確かさ(下の切り .03 で、机上の開く step が記録の ±5 step 以内): {len(ok3)}/{len(rows)}  うち縁つまみの型 {sum(r[3] for r in ok3)}/{sum(r[3] for r in rows)}・それ以外 {sum(not r[3] for r in ok3)}/{sum(not r[3] for r in rows)}")
for FL in (.02, .01):
    d = []; early = []
    for r in ok3:
        o1, m = r[6][FL]
        if m is None: continue
        d.append(o1 - m[0])
        if m[1] > .05: early.append((r[1][:60], m[0], o1, round(100 * m[1], 1)))
    d = np.array(d)
    print(f"下の切り {FL}: 机上で再現できた {len(ok3)} 本のうち、離すのが 5 step 以上早まる {int((d >= 5).sum())} 本(早まる step の合計 {int(d[d >= 5].sum())}・最大 {int(d.max())})・変わらない(±4) {int((np.abs(d) < 5).sum())}・遅くなる {int((d <= -5).sum())}・置き場から水平 5cm 以上で開く {len(early)} 本 {early[:6]}")
print("本ごと(記録の離す step − 机上の開く step が大きい順、上位 14):")
for r in sorted(rows, key=lambda r: -(r[6][.03][0] - (first(r[6][.02]) or r[6][.03][0])))[:14]:
    o1 = r[6][.03][0]; print(f"  {r[0][-4:]} {r[1][:58]:58s} step {r[4]:3d} 高さの差 {100 * r[5]:+5.1f}  記録の離す {o1:3d}  机上: .03 → {first(r[6][.03])}  .02 → {first(r[6][.02])}  .01 → {first(r[6][.01])}")
