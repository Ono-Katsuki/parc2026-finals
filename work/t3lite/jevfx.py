#!/usr/bin/env python3
"""★ 11/19 什器の型を Qwen の途中の層から読む(ユーザーの指示)。
   根拠: fx_net5(DINO + 点 + 単語埋め込みの平均)は誤認 0 だが、学習外の言い換え(power on / activate)で 53 枚を什器でないと答え、抜いた場面は 233/1050。
   什器用の Qwen(qwen_fx)は絵と指示文を一緒に読み済み → 問いの最後の位置の隠れ状態(生成なし・1 回の順伝播)→ 小さい頭で [型 0/1/2/3, 手首 90°]。
   特徴: 什器の画は (学習の言い換え) + 一部に (学習に使わない言い換え) と (掴んで置く指示文に差し替え = 型 0)。掴んで置く画は元の指示文。
   usage: jevfx.py feat → work/t3lite/jevq/fxfeat.npz(印 JEVFX_FEAT_DONE) / jevfx.py head → 抜いた 3 場面と全場面の両方で頭を学習して表示(印 JEVFX_DONE)"""
import glob, json, os, sys, time, collections
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fx_net5 import para
S = "work/t3lite/"; M = "work/t3sub_q/model_weights/qwen_fx"; dev = "mps"; LQ = [8, 12, 16, 20, 24]; OUT = S + "jevq/fxfeat.npz"
HO = ("SCENE2_open_the_top_drawer", "SCENE5_close_the_top_drawer", "SCENE9_turn_on_the_stove")
def feats():
    from PIL import Image; from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(M); mdl = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.float16).to(dev).eval(); nl = mdl.config.text_config.num_hidden_layers if hasattr(mdl.config, "text_config") else 99; lq = [l for l in LQ if l <= nl]
    def feat(raw, ins):   # 問いは policy_server._ask と同じ文面
        q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
             "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
        txt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
        im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448)); x = proc(text=[txt], images=[im], return_tensors="pt").to(dev); x["pixel_values"] = x["pixel_values"].to(torch.float16)
        with torch.no_grad(): o = mdl(**x, output_hidden_states=True)
        return np.stack([o.hidden_states[l][0, -1].float().cpu().numpy() for l in lq]).astype(np.float16)
    rng = np.random.default_rng(0); X, Y, K, N, T = [], [], [], [], []; t0 = time.time()
    def add(raw, ins, y, kind, name): X.append(feat(raw, ins)); Y.append(y); K.append(kind); N.append(name); T.append(ins)
    NEG = [("gt_view", 300), ("gt_view2", 400), ("gt_pool", 400), ("gt_cover", 400), ("gt_train", 300), ("gt_t3d", 150), ("gt_cad", 150)]; VAL = [("gt_u40", 400), ("gt_view_ho", 400)]; NT = []
    for dirs, kind in ((NEG, "neg"), (VAL, "negv")):
        for d, n in dirs:
            fs = sorted(glob.glob(S + d + "/*.npz")); fs = [fs[i] for i in rng.permutation(len(fs))[:n]]
            for f in fs:
                try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); ins = m["instruction"]; im = np.asarray(z["image"], np.uint8)
                except Exception: continue
                if not ins or im.shape != (128, 128, 3) or im.mean() < 5: continue
                add(im, ins, [0, 0], kind + ":" + d, m.get("obj_name", "") or "")
                if kind == "neg": NT.append(ins)
            print(d, len(X), "枚 %.2f 秒/枚" % ((time.time() - t0) / max(1, len(X))), flush=True)
    NT = sorted(set(NT))
    for d in ("gt_fx", "gt_fx2", "gt_fx_v", "gt_fx_r"):
        for f in sorted(glob.glob(S + d + "/*.npz")):
            try: z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); ins = m["instruction"]; im = np.asarray(z["image"], np.uint8); y = [int(m["mode"]), int(abs(float(m["yaw"]) - 90) < 1)]
            except Exception: continue
            if not ins or im.shape != (128, 128, 3) or im.mean() < 5: continue
            nm = d + "|" + m["task"][2:60]
            if d == "gt_fx_r": add(im, ins, y, "fxr", nm); add(im, para(ins, rng, True), y, "fxr_va", nm); continue
            add(im, ins if rng.random() < .3 else para(ins, rng), y, "fx", nm)
            if rng.random() < .4: add(im, para(ins, rng, True), y, "fx_va", nm)
            if rng.random() < .3: add(im, NT[int(rng.integers(len(NT)))], [0, 0], "fx_sw", nm)
        print(d, len(X), "枚", flush=True)
    np.savez(OUT, X=np.stack(X), Y=np.asarray(Y, np.int64), K=np.array(K), N=np.array(N), T=np.array(T), L=np.array(lq)); print("JEVFX_FEAT_DONE", len(X), flush=True)
def head():
    z = np.load(OUT); X, Y, K, N, L = z["X"].astype(np.float32), z["Y"], z["K"], z["N"], z["L"]; ho = np.array([any(h in n for h in HO) for n in N]); kd = np.array([k.split(":")[0] for k in K])
    print("特徴", X.shape, dict(collections.Counter(kd)), flush=True)
    for name, hold in (("場面を 3 つ抜く", True), ("全場面", False)):
        tr = np.isin(kd, ["neg", "fx", "fx_sw"]) & ~(ho & hold)
        for li, l in enumerate(L):
            torch.manual_seed(0); x = torch.tensor(X[:, li]); mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6; x = ((x - mu) / sd).to(dev); y = torch.tensor(Y).to(dev); it = torch.tensor(np.where(tr)[0]).to(dev)
            cw = torch.tensor([(tr.sum() / (4.0 * max(1, (Y[tr, 0] == k).sum()))) ** .5 for k in range(4)], dtype=torch.float32, device=dev)
            net = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(x.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(256, 5)).to(dev); opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=.1)
            for _ in range(60):
                net.train(); ix = it[torch.randperm(len(it), device=dev)]
                for j in range(0, len(ix), 64):
                    b = ix[j:j + 64]; o = net(x[b]); p1 = y[b, 0] == 1; loss = torch.nn.functional.cross_entropy(o[:, :4], y[b, 0], weight=cw) + (torch.nn.functional.binary_cross_entropy_with_logits(o[p1, 4], y[b][p1, 1].float()) if bool(p1.any()) else 0.0); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): o = net(x).cpu().numpy()
            c = o[:, :4].argmax(1); e = c != Y[:, 0]; ey = ((o[:, 4] > 0).astype(int) != Y[:, 1]) & (Y[:, 0] == 1); r = []
            for lab, msk in (("学習", tr), ("誤認(u40+view_ho)", kd == "negv"), ("抜いた場面 学習の言い換え", (kd == "fx") & ho), ("抜いた場面 学習外の言い換え", (kd == "fx_va") & ho), ("残りの場面 学習外の言い換え", (kd == "fx_va") & ~ho), ("差し替え(抜いた場面)", (kd == "fx_sw") & ho), ("gt_fx_r 元", kd == "fxr"), ("gt_fx_r 学習外の言い換え", kd == "fxr_va")):
                if msk.sum(): r.append("%s %d/%d(向き %d)" % (lab, e[msk].sum(), msk.sum(), ey[msk].sum()))
            print(f"[{name}] 層 {l}: " + " | ".join(r), flush=True)
            bad = collections.Counter(N[i].split("|")[-1][:44] + "→%d" % c[i] for i in np.where(e & ~tr)[0]); print("    外した所:", dict(bad.most_common(4)), flush=True)
            if not hold: torch.save({"net": net.state_dict(), "mu": mu, "sd": sd, "layer": int(l)}, S + f"jevq/fxhead_L{l}.pt")
    print("JEVFX_DONE", flush=True)
if __name__ == "__main__": feats() if sys.argv[1] == "feat" else head()
