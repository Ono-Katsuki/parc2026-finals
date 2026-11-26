#!/usr/bin/env python3
"""t=0 の写し(検証専用)に向きの網 ry を単体でかけ、「回してつまむ」のロジットの余裕を課題ごとに並べる(cpu)。 usage: ry_margin.py <組_k…>"""
import sys, json, glob, numpy as np, torch, importlib.util
from transformers import AutoModel
D = "work/t3sub_kzs15fdcgys/model_weights/"; src = open("work/t3sub_kzs15fdcgys/policy_server.py").read(); i = src.index("class _RyNet"); j = src.index("class _YawNet"); ns = {}; exec(src[i:j], ns)
dino = AutoModel.from_pretrained(D + "dinov2").eval(); Y = torch.load(D + "yaw.pt", weights_only=False, map_location="cpu"); G = int(Y["G"]); sc = float(Y["sc"]); P = torch.as_tensor(Y["P"]); pmu = torch.as_tensor(Y["pmu"])
R_ = torch.load(D + "ry.pt", weights_only=False, map_location="cpu"); net = ns["_RyNet"](int(R_["d"])).eval(); net.load_state_dict(R_["net"])
MEAN = torch.tensor([.485, .456, .406])[None, :, None, None]; STD = torch.tensor([.229, .224, .225])[None, :, None, None]
for s in sys.argv[1:]:
    R = json.load(open(f"work/t3lite/fxh/rq_kzs15fdcgyscdbg_{s}.json")); F = sorted(glob.glob(f"work/t3lite/fxh/rq_kzs15fdcgyscdbg_{s}.dbg.jsonl.snap/*.npz")); T = {}
    print(s, "写し", len(F), "回", len(R))
    for f in F:
        z = np.load(f, allow_pickle=True); kd = z["kd"]; ins = str(z["ins"]); nrq = int(z["nrq"])
        if nrq: continue
        with torch.no_grad():
            x = torch.as_tensor(np.ascontiguousarray(z["img"])).permute(2, 0, 1)[None].float() / 255
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - MEAN) / STD
            h = ((dino(pixel_values=x).last_hidden_state[:, 1:] - pmu) @ P.T).reshape(1, G, G, -1).permute(0, 3, 1, 2) / sc
            g = torch.as_tensor(((np.asarray(z["pk"][:3], np.float32) - np.array([0.0, 0.0, 1.0], np.float32)) / np.array([0.3, 0.3, 0.2], np.float32))[None])
            o = net(h, g)[0].numpy()
        T.setdefault(ins[:70], []).append((float(o[0]), bool(kd[4] > 0), float(z["o"][0]) if "o" in z.files else None))
    for k, v in T.items(): print("   ", k.ljust(70), "縁" if v[0][1] else "  ", " ".join(f"{a:+.1f}" for a, _, _ in v), "| 記録", " ".join("-" if c is None else f"{c:+.1f}" for _, _, c in v))
