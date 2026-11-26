import io, sys, collections, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import yaw_net as YN, fp_net as FP
from PIL import Image
W = sys.argv[1]; dev = "mps"; enc = YN.Enc("work/t3lite/refd/dref6.pt", dev); C = torch.load(W, map_location="cpu"); m = FP.FPNet(int(C["d"]), no=int(C["no"])).to(dev).eval(); m.load_state_dict(C["net"])
dec = lambda b: np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"))
rng = np.random.default_rng(0)
for nm in sys.argv[2:]:
    z = np.load(f"work/t3lite/yawd/{nm}.npz", allow_pickle=True); n = len(z["F"]); ix = np.arange(n) if n <= 400 else rng.choice(n, 400, replace=False)
    E = collections.defaultdict(list)
    for s in range(0, len(ix), 64):
        j = ix[s:s + 64]; F = enc(np.stack([dec(z["F"][i]) for i in j])); P = z["P"][j].astype(np.float64); p = P + rng.normal(0, .02, P.shape) * np.array([1, 1, .3])
        g = torch.as_tensor(((p - YN.GMU) / YN.GSD).astype(np.float32), device=dev)
        with torch.no_grad(): y = m(F.to(dev), g).cpu().numpy()
        d = np.degrees(np.arctan2(y[:, 1], y[:, 0]))
        for i, a in zip(j, d): E[str(z["N"][i])[2:].replace("KITCHEN_SCENE", "KS").replace("the_frying_pan", "fp")[:34]].append(abs((a - float(z["Y"][i]) + 180) % 360 - 180))
    print(nm)
    for t, e in sorted(E.items()): e = np.array(e); print("  %-34s n %3d 中央 %4.1f 90%% %5.1f 10度超 %2d 20度超 %2d" % (t, len(e), np.median(e), np.percentile(e, 90), (e > 10).sum(), (e > 20).sum()))
