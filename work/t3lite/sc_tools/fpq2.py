import io, json, math, sys, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import yaw_net as YN, fp_net as FP
from PIL import Image
W = sys.argv[1] if len(sys.argv) > 1 else "work/t3lite/yawd/fpn4.pt"
dev = "mps"; enc = YN.Enc("work/t3lite/refd/dref6.pt", dev); C = torch.load(W, map_location="cpu"); m = FP.FPNet(int(C["d"]), no=int(C["no"])).to(dev).eval(); m.load_state_dict(C["net"])
dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"))
def run(F, p):
    g = torch.as_tensor(((p - YN.GMU) / YN.GSD).astype(np.float32), device=dev)
    with torch.no_grad(): y = m(F.expand(len(p), -1, -1, -1).to(dev), g).cpu().numpy()
    return np.degrees(np.arctan2(y[:, 1], y[:, 0])), y[:, 2:4] * FP.OSC
R = []
for nm, qj in (("fp_w", "gtrw"), ("fp_g", "gtrh"), ("fp_u", "u40")):
    z = np.load(f"work/t3lite/yawd/{nm}.npz", allow_pickle=True); Q = {(r["task"], r["ep"]): np.array(json.loads(r["ans"])["pick"]) / 1000 for r in json.load(open(f"work/t3lite/ground13_{qj}.json"))}
    for i in range(len(z["F"])):
        k = (str(z["N"][i]), int(z["E"][i])); F = enc(dec(z["F"][i])[None]).cpu(); P = z["P"][i].astype(np.float64); th = float(z["Y"][i]); q = Q[k]
        if np.linalg.norm(q[:2] - P[:2]) > .2: continue
        de = lambda d: abs((d - th + 180) % 360 - 180)
        o = [de(run(F, x[None])[0][0]) for x in (q, P, np.r_[q[:2], P[2]], np.r_[P[:2], q[2]])]
        print("%s %-40s %d 見当のずれ 水平 %4.1f 高さ %+5.1f | 向きの誤差: 見当 %3.0f 本当 %3.0f 見当xy+本当z %3.0f 本当xy+見当z %3.0f" % (nm[-1], k[0][2:42], k[1], np.linalg.norm(q[:2] - P[:2]) * 100, (q[2] - P[2]) * 100, *o))
