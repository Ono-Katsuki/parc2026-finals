#!/usr/bin/env python3
"""★ 11/04 距離当てモデル(ユーザーの指示): Qwen の文字の数値は mm で外れる → 小さな MLP で移動量を直接回帰。
   入力: DINOv2(正面・手首)・Qwen の掴む/置く位置(画面上 5 次元、最初の画面)・指示文(Qwen2.5 の平均)・状態。出力: 次にグリッパが変わる地点までの移動量(10cm 単位 3)・その向きの軸角 3・開閉 1。
   train: dist_head.py train --out O --head H [--text-off]   serve: dist_head.py serve --out O --head H --port P   8 手ごとに推論し、移動量へ P 制御で追従"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import t3lite
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--out", default="/work/a3"); ap.add_argument("--head", default="dist.pt"); ap.add_argument("--text-off", action="store_true"); ap.add_argument("--port", type=int, default=8750)
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=2048); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--hidden", type=int, default=1024); ap.add_argument("--every", type=int, default=8); ap.add_argument("--gain", type=float, default=8.0)
ap.add_argument("--vlm-adapter", default="/work/t3g/ft_q4b"); ap.add_argument("--instr-fix", default="/work/kit/work/evalcfg/r3_instr_fix.json"); a = ap.parse_args()
def net_of(d, h):
    return torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, 7))
if a.cmd == "train":
    O = Path(a.out); D = torch.load(O / "feats.pt", weights_only=False, map_location="cpu"); N = len(D["s"]); nf = N
    ff = np.memmap(O / D["ff_bin"], np.float16, "r", shape=(N, D["dimg1"])); fw = np.memmap(O / D["fw_bin"], np.float16, "r", shape=(N, D["dimg1"]))
    G = np.load(O / "feats.pt.goals.npy"); GP = np.load(O / "feats.pt.goalpx.npy"); s = np.asarray(D["s"], np.float32); ep = np.asarray(D["ep"]); ti = np.asarray(D["ti"]); ac0 = np.asarray(D["a"])[:, 0, 6]
    enc = t3lite.Enc("cuda", qwen="Qwen/Qwen2.5-0.5B", layer=12, image=False); tx = np.stack([enc.text(x) for x in D["texts"]]).astype(np.float32); del enc
    ok = ~np.isnan(G[:, 0]) & ~np.isnan(GP[ep, 0]); idx = np.where(ok)[0]; print(f"コマ {N}・使う {len(idx)}", flush=True)
    gp = np.nan_to_num(GP); gp5 = np.concatenate([gp[:, :4] * 2 - 1, gp[:, 4:]], 1).astype(np.float32)
    # 向きの正解: 同じ手本の、次にグリッパが変わるコマの向きは goals に無い → 今の向きとの差でなく閉じる所の向きが要る。今回は手本の同じ区間の最後のコマの軸角
    rot = s[:, 3:6].copy(); order = np.lexsort((np.arange(N), ep))
    i = N - 1
    last = {}
    for j in order[::-1]:
        key = (ep[j], tuple(np.round(np.nan_to_num(G[j]), 4)))
        if key not in last: last[key] = rot[j]
        rot[j] = last[key]
    dev = "cuda"; to = lambda x: torch.as_tensor(np.asarray(x, np.float32))
    def stat(x):
        m = np.zeros(x.shape[1]); q = np.zeros(x.shape[1])
        for j in range(0, len(x), 65536):
            c = np.asarray(x[j:j + 65536], np.float64); m += c.sum(0); q += (c * c).sum(0)
        m /= len(x); return m.astype(np.float32), (np.sqrt(np.clip(q / len(x) - m * m, 0, None)) + 1e-6).astype(np.float32)
    mf, sf = stat(ff); mw, sw = stat(fw); ms, ss = s.mean(0), s.std(0) + 1e-6; mt, st = tx[ti].mean(0), tx[ti].std(0) + 1e-6
    F = ((to(ff) - to(mf)) / to(sf)).to(dev); W = ((to(fw) - to(mw)) / to(sw)).to(dev); S_ = ((to(s) - to(ms)) / to(ss)).to(dev); T_ = to((tx - mt) / st).to(dev); TI = torch.as_tensor(ti).long().to(dev); GPt = to(gp5).to(dev); EP = torch.as_tensor(ep).long().to(dev)
    Ym = to(np.clip(np.nan_to_num(G - s[:, :3]) / 0.1, -8, 8)).to(dev); Yr = to(rot).to(dev); Yg = to(ac0 > 0).to(dev)
    def X(i): return torch.cat([F[i], W[i], (T_[TI[i]] * (0 if a.text_off else 1)), GPt[EP[i]], S_[i]], 1)
    eps = np.unique(ep); va_e = np.random.default_rng(0).choice(eps, len(eps) // 20, replace=False); va = np.isin(ep, va_e)
    tr = torch.as_tensor(idx[~va[idx]]).to(dev); vl = torch.as_tensor(idx[va[idx]]).to(dev)
    net = net_of(F.shape[1] + W.shape[1] + T_.shape[1] + 5 + 8, a.hidden).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4); tot = a.epochs * (len(tr) // a.batch + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=tot, pct_start=0.05)
    def loss_of(p, i):
        return (p[:, :3] - Ym[i]).abs().mean() + 0.3 * (p[:, 3:6] - Yr[i]).abs().mean() + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(p[:, 6], Yg[i])
    for e in range(a.epochs):
        net.train(); pm = tr[torch.randperm(len(tr), device=dev)]
        for j in range(0, len(pm), a.batch):
            i = pm[j:j + a.batch]; l = loss_of(net(X(i)), i); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if (e + 1) % 5 == 0:
            net.eval()
            with torch.no_grad():
                d = []; g = []
                for j in range(0, len(vl), 8192):
                    i = vl[j:j + 8192]; p = net(X(i)); d.append(((p[:, :3] - Ym[i]) * 10).norm(dim=1).cpu()); g.append(((p[:, 6] > 0).float() == Yg[i]).float().cpu())
                d = torch.cat(d); print(f"  epoch {e + 1}: 検証(別の手本)の移動量の誤差 中央 {d.median():.1f}cm・開閉の正解 {torch.cat(g).mean():.3f}", flush=True)
    torch.save({"net": net.state_dict(), "d": F.shape[1] + W.shape[1] + T_.shape[1] + 5 + 8, "h": a.hidden, "mf": mf, "sf": sf, "mw": mw, "sw": sw, "ms": ms, "ss": ss, "mt": mt, "st": st, "text_off": a.text_off, "img_size": int(D["img_size"])}, O / a.head); print("TRAIN_DONE", flush=True)
else:
    import msgpack, uvicorn
    from fastapi import FastAPI, Request, Response
    from PIL import Image
    from scipy.spatial.transform import Rotation as Rt
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    C = torch.load(Path(a.out) / a.head, weights_only=False, map_location="cpu"); dev = "cuda"
    net = net_of(C["d"], C["h"]).to(dev); net.load_state_dict(C["net"]); net.eval(); enc = t3lite.Enc(dev, qwen="Qwen/Qwen2.5-0.5B", layer=12, img_size=C["img_size"]); fix = json.load(open(a.instr_fix))
    n4 = "Qwen/Qwen3.5-4B"; vp = AutoProcessor.from_pretrained(n4); vp.tokenizer.padding_side = "left"; vm = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(n4, dtype=torch.bfloat16).to(dev), a.vlm_adapter).merge_and_unload().eval()
    def vlm(im, ins):
        q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? Answer only JSON: {{\"object\": <name>, \"pick\": [x, y], \"place\": [x, y] or null}}.")
        t = vp.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
        x = vp(text=[t], images=[Image.fromarray(np.ascontiguousarray(im[::-1, ::-1])).resize((448, 448))], return_tensors="pt").to(dev); x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
        with torch.no_grad(): ans = vp.batch_decode(vm.generate(**x, max_new_tokens=60, do_sample=False)[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        def pt(k):
            g = re.search(rf'"{k}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans); return [float(g.group(1)) / 1000, float(g.group(2)) / 1000] if g else None
        p, pl = pt("pick"), pt("place"); v = np.array((p or [0, 0]) + (pl or [0, 0]), np.float32) * 2 - 1; return np.r_[v, [1.0 if pl else 0.0]].astype(np.float32)
    app = FastAPI(); S = dict(ins="", tx=None, gp=None, n=0, t=None, rv=None, g=-1.0)
    @app.get("/health")
    def h(): return {"status": "ok"}
    @app.post("/reset")
    async def r(request: Request):
        b = await request.body(); i = json.loads(b).get("instruction", "") if b else ""; i = fix.get(i, i); S.update(ins=i, tx=(enc.text(i) - C["mt"]) / C["st"] * (0 if C["text_off"] else 1), gp=None, n=0, t=None, rv=None, g=-1.0); return {"status": "ok"}
    @app.post("/act")
    async def act(request: Request):
        raw = msgpack.unpackb(await request.body(), raw=False); o = {k: np.frombuffer(v["data"], dtype=np.dtype(v["dtype"])).reshape(v["shape"]) for k, v in raw.items()}
        e, q = o["robot0_eef_pos"].astype(np.float64), o["robot0_eef_quat"].astype(np.float64)
        if S["n"] % a.every == 0:
            f, w = np.asarray(o["agentview_image"], np.uint8), np.asarray(o["robot0_eye_in_hand_image"], np.uint8)
            if S["gp"] is None: S["gp"] = vlm(f, S["ins"])
            s9 = np.r_[o["robot0_eef_pos"].reshape(3), o["robot0_eef_quat"].reshape(4), o["robot0_gripper_qpos"].reshape(2)].astype(np.float32); s8 = (t3lite.state8(s9) - C["ms"]) / C["ss"]
            x = np.r_[(enc.img(f[None])[0] - C["mf"]) / C["sf"], (enc.img(w[None])[0] - C["mw"]) / C["sw"], S["tx"], S["gp"], s8].astype(np.float32)
            with torch.no_grad(): p = net(torch.as_tensor(x[None]).to(dev))[0].cpu().numpy()
            S["t"], S["rv"], S["g"] = e + p[:3] * 0.1, p[3:6], (1.0 if p[6] > 0 else -1.0)
        S["n"] += 1; v = np.clip((S["t"] - e) * a.gain, -1, 1); w_ = np.clip((Rt.from_rotvec(S["rv"]) * Rt.from_quat(q).inv()).as_rotvec() / 0.5, -1, 1)
        return Response(content=msgpack.packb({"data": np.r_[v, w_, [S["g"]]].astype(np.float32).tobytes()}, use_bin_type=True), media_type="application/x-msgpack")
    print("距離当ての手", a.port, flush=True); uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
