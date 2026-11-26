import io, json, math, sys, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import yaw_net as YN, fp_net as FP
from PIL import Image
W = sys.argv[1] if len(sys.argv) > 1 else "work/t3lite/yawd/fpn4.pt"
dev = "mps"; enc = YN.Enc("work/t3lite/refd/dref6.pt", dev); C = torch.load(W, map_location="cpu"); m = FP.FPNet(int(C["d"]), no=int(C["no"])).to(dev).eval(); m.load_state_dict(C["net"])
dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"))
def run(F, p):   # F [1,d,G,G] p [n,3] → 向き(度) n・中心の直し n×2
    g = torch.as_tensor(((p - YN.GMU) / YN.GSD).astype(np.float32), device=dev)
    with torch.no_grad(): y = m(F.expand(len(p), -1, -1, -1).to(dev), g).cpu().numpy()
    return np.degrees(np.arctan2(y[:, 1], y[:, 0])), y[:, 2:4] * FP.OSC, y[:, :2]
rng = np.random.default_rng(0); R = []
for nm, qj in (("fp_w", "gtrw"), ("fp_g", "gtrh"), ("fp_u", "u40")):
    z = np.load(f"work/t3lite/yawd/{nm}.npz", allow_pickle=True); Q = {(r["task"], r["ep"]): np.array(json.loads(r["ans"])["pick"]) / 1000 for r in json.load(open(f"work/t3lite/ground13_{qj}.json"))}
    for i in range(len(z["F"])):
        k = (str(z["N"][i]), int(z["E"][i])); 
        if k not in Q: continue
        F = enc(dec(z["F"][i])[None]).cpu(); P = z["P"][i].astype(np.float64); th = math.radians(float(z["Y"][i])); u = np.array([math.cos(th), math.sin(th)]); hp = P[:2] + u * .15; q = Q[k]
        def err(c, d): 
            de = abs((d - math.degrees(th) + 180) % 360 - 180); ud = np.array([math.cos(math.radians(d)), math.sin(math.radians(d))]); return de, np.linalg.norm(c - P[:2]) * 100, np.linalg.norm(c + ud * .15 - hp) * 100
        out = [np.linalg.norm(q[:2] - P[:2]) * 100]
        d, dc, _ = run(F, q[None]); out += list(err(q[:2] + dc[0], d[0]))                                   # 1 回
        p2 = np.r_[q[:2] + dc[0], q[2]]; d2, dc2, _ = run(F, p2[None]); out += list(err(p2[:2] + dc2[0], d2[0]))   # 2 回
        p3 = np.r_[p2[:2] + dc2[0], q[2]]; d3, dc3, _ = run(F, p3[None]); out += list(err(p3[:2] + dc3[0], d3[0]))  # 3 回
        J = np.tile(p3, (16, 1)); J[:, :2] += rng.normal(0, .015, (16, 2)); dj, dcj, cs = run(F, J); cm = (J[:, :2] + dcj).mean(0); dm = math.degrees(math.atan2(cs[:, 1].mean(), cs[:, 0].mean())); out += list(err(cm, dm))   # 3 回 + ゆらして平均
        R.append((nm, k[0][2:40], k[1], out))
for r in R:
    o = r[3]; print("%s %-38s %d 見当 %4.1f | 1回 向き %3.0f 中心 %4.1f 柄 %4.1f | 2回 %3.0f %4.1f %4.1f | 3回 %3.0f %4.1f %4.1f | 平均 %3.0f %4.1f %4.1f" % (r[0][-1], r[1], r[2], *o))
A = np.array([r[3] for r in R]); print("柄の点 2.5cm 内: 1回 %d 2回 %d 3回 %d 平均 %d / %d  | 中央 %.1f %.1f %.1f %.1f" % ((A[:, 3] < 2.5).sum(), (A[:, 6] < 2.5).sum(), (A[:, 9] < 2.5).sum(), (A[:, 12] < 2.5).sum(), len(A), *np.median(A[:, [3, 6, 9, 12]], 0)))
