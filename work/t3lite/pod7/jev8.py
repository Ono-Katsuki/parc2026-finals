"""★ 11/20 Pod 用 Jev 化 2(ユーザーの指示): 11/18 に生成と並んだ形(jevq3.py (d))をそのまま広げる。
   jev7.py(生成なし・学習する問い 2 本)は 1 周目の後 掴む 4.1cm で生成 1.5cm に届かず打ち切り。違いは問いの出どころだった → ここでは Qwen 自身の答えの途中の位置から読む:
     掴む点の問い = 答えの `"pick": [` の最後のトークンの隠れ状態(座標を書く直前)/ 置く点の問い = `"place": [` の最後のトークン / 鍵 = 画像トークン 196 個の隠れ状態
     頭 = jevq3.py (d) の指し示す頭(196 個のどれかのぼかしラベルの分類 + トークン内のずれ ±6px)。高さは生成の答えの数字をそのまま使う(生成の高さは中央 0.0cm)。
   11/18 の (d) は 10px 超が 8%(生成 15%)= 大外しが半分。11/20 の通しで「効くのは 6cm 超の大外しだけ」と出たので、見るのは中央値でなく 6cm 超・20cm 超の本数と、生成との画ごとの対。
   段 feat: 本体(LoRA を焼き込み・凍結)で特徴を取り置く。学習の画は正解の答えを教師強制で入れる(座標の直前までなので正解は漏れない。置く点の問いの前には正解の掴む点の数字が入る)。
            確かめの画は、生成の物差し qv7.py が記録した Qwen 自身の答え(qv_*.json の ans)をそのまま入れる = 推論時と同じ(生成 1 回 + 読み直しの前向き 1 回)。
   段 head: 取り置きで頭を学習し、確かめの画で生成と対で比べる(同じ画・同じ逆投影・同じ高さ)。
   usage: python jev8.py feat <モデル> <LoRA> <出力 dir> --train dir,dir,... --qv out/qv_ft23b.json
          python jev8.py head <特徴 dir> [--epochs 40]     印 FEAT_DONE / JEV8_DONE"""
import argparse, glob, json, os, re, sys, time
import numpy as np, torch
F = torch.nn.functional
LQ = [14, 18]; LK = [14]; dev = "cuda" if torch.cuda.is_available() else "mps"
RP = re.compile(r'"pick"\s*:\s*\['); RT = re.compile(r'"place"\s*:\s*\[')
name_of = lambda o: re.sub(r"_\d+$", "", o).replace("akita_", "").replace("_", " ")


def d3(key, ans):
    m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
    return None if not m else [float(m.group(k)) for k in (1, 2, 3)]


def back(r, c, z_, CM):   # qv7.py の d3 と同じ逆投影(u = 列, v = 行)
    u, v = c, r; A = np.array([[CM[0, 0] - u * CM[2, 0], CM[0, 1] - u * CM[2, 1]], [CM[1, 0] - v * CM[2, 0], CM[1, 1] - v * CM[2, 1]]]); b = -np.array([(CM[0, 2] - u * CM[2, 2]) * z_ + CM[0, 3] - u * CM[2, 3], (CM[1, 2] - v * CM[2, 2]) * z_ + CM[1, 3] - v * CM[2, 3]])
    try: return np.r_[np.linalg.solve(A, b), z_]
    except np.linalg.LinAlgError: return None


if sys.argv[1] == "feat":
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("model"); ap.add_argument("lora"); ap.add_argument("out"); ap.add_argument("--train", default=""); ap.add_argument("--qv", default=""); ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model); tok = proc.tokenizer; IMG = tok.convert_tokens_to_ids("<|image_pad|>")
    model = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32), a.lora).merge_and_unload().to(dev).eval()
    if os.environ.get("JEV_DT") == "bf16": model = model.to(torch.bfloat16)   # 確かめ: 採点機(cuda)は bfloat16 で読む → 頭の点が変わらないか
    CAMS = {k: np.array(v) for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cams.json"))).items()}
    ex_ans = '{"object": "black bowl", "pick": [758, 281, 1126], "place": [406, 641, 875]}'; whole = tok(ex_ans, add_special_tokens=False)["input_ids"]
    parts = sum((tok(s, add_special_tokens=False)["input_ids"] for s in (ex_ans[:RP.search(ex_ans).end()], ex_ans[RP.search(ex_ans).end():RT.search(ex_ans).end()], ex_ans[RT.search(ex_ans).end():])), [])
    print("答えのトークン:", tok.convert_ids_to_tokens(whole), "| 切って符号化しても同じ", whole == parts, flush=True)

    def feat(raw, ins, ans):   # → 掴む点の問い [len(LQ), D]・置く点の問い [len(LQ), D] か None・鍵 [len(LK), 196, D]
        q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
             "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
        txt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
        x = proc(text=[txt], images=[Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448))], return_tensors="pt").to(dev)
        x["pixel_values"] = x["pixel_values"].to(model.dtype)
        mp = RP.search(ans); mt = RT.search(ans)
        if not mp or (mt and mt.start() < mp.end()): return None
        A = tok(ans[:mp.end()], add_special_tokens=False)["input_ids"]; B = tok(ans[mp.end():mt.end()], add_special_tokens=False)["input_ids"] if mt else []
        n0 = x["input_ids"].shape[1]; ext = torch.tensor([A + B], device=dev); x = dict(x)   # 列の長さを持つ入力(トークンの種別など)は全部、文字トークン(0)で伸ばす
        for k_ in list(x):
            if torch.is_tensor(x[k_]) and x[k_].ndim == 2 and x[k_].shape[1] == n0: x[k_] = torch.cat([x[k_], ext if k_ == "input_ids" else torch.ones_like(ext) if k_ == "attention_mask" else torch.zeros_like(ext).to(x[k_].dtype)], 1)
        ids = x["input_ids"]
        with torch.no_grad(): hs = model(**x, output_hidden_states=True).hidden_states
        im = (ids[0] == IMG).nonzero()[:, 0]; pa = n0 + len(A) - 1
        return (torch.stack([hs[l][0, pa] for l in LQ]).half().cpu().numpy(), torch.stack([hs[l][0, -1] for l in LQ]).half().cpu().numpy() if mt else None, torch.stack([hs[l][0, im] for l in LK]).half().cpu().numpy())

    def run(items, dst):   # items: (npz, 答えの文 か None(= 正解から作る), 行の控え)
        QP, QT, HT, K, YP, YT, META = [], [], [], [], [], [], []; t0 = time.time(); skip = 0
        for n, (f, ans, row) in enumerate(items):
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = np.asarray(z["image"], np.uint8); H, W = raw.shape[:2]; P_ = m["pix_rowcol"]; W_ = m["world"]; D_ = m.get("pix_depth", {})
            if ans is None:   # 学習: ft7.py と同じ選び方・同じ答えの形
                if (H, W) != (128, 128) or "obj" not in P_ or not m["obj_name"] or D_.get("obj", 1.0) <= 0 or not (0 <= P_["obj"][0] < H and 0 <= P_["obj"][1] < W) or ("tgt" in P_ and D_.get("tgt", 1.0) <= 0): continue
                rc = lambda k: [round((W - 1 - min(max(P_[k][1], 0), W - 1)) / W * 1000), round(min(max(P_[k][0], 0), H - 1) / H * 1000), round(float(W_[k][2]) * 1000)]
                ans = json.dumps({"object": name_of(m["obj_name"]), "pick": rc("obj"), "place": rc("tgt") if "tgt" in W_ and "tgt" in P_ else None})
            r = feat(raw, m["instruction"], ans)
            if r is None: skip += 1; continue
            cl = lambda k: [min(max(float(P_[k][0]), 0), H - 1), min(max(float(P_[k][1]), 0), W - 1)]; ht = r[1] is not None and "tgt" in P_
            QP.append(r[0]); QT.append(r[1] if r[1] is not None else np.zeros_like(r[0])); HT.append(ht); K.append(r[2]); YP.append(cl("obj")); YT.append(cl("tgt") if "tgt" in P_ else [0., 0.])
            CM = np.asarray(z["cm"], np.float64) if "cm" in z.files else CAMS[[k for k in ("KITCHEN", "LIVING_ROOM", "STUDY") if k in m["task"]][0]]
            META.append(dict(f=os.path.basename(f), d=f.split("/")[-2], task=m["task"], ans=ans, cm=CM.tolist(), wobj=list(map(float, W_["obj"])), wtgt=list(map(float, W_["tgt"])) if "tgt" in W_ else None, row=row))
            if (n + 1) % 500 == 0: print(f"  {dst} {n + 1}/{len(items)} {(time.time() - t0) / (n + 1):.2f}秒/枚", flush=True)
        np.save(f"{a.out}/{dst}_qp.npy", np.stack(QP)); np.save(f"{a.out}/{dst}_qt.npy", np.stack(QT)); np.save(f"{a.out}/{dst}_k.npy", np.stack(K)); np.save(f"{a.out}/{dst}_y.npy", np.c_[np.array(YP), np.array(YT), np.array(HT, float)])
        json.dump(META, open(f"{a.out}/{dst}_meta.json", "w")); print(f"{dst}: {len(QP)} 枚(置く点の問いあり {sum(HT)}・答えに pick が無くて飛ばし {skip}){time.time() - t0:.0f}秒", flush=True)

    if a.qv:
        R = json.load(open(a.qv))
        for d in sorted({r["d"] for r in R}): run([(f"{d}/{r['f']}", r["ans"], dict(a=r["a"], b=r["b"], tin=r["tin"])) for r in R if r["d"] == d][:a.max or None], "ev_" + d)
    if a.train:
        fs = [f for d in a.train.split(",") for f in sorted(glob.glob(d + "/*.npz"))]; run([(f, None, None) for f in fs][:a.max or None], "tr")
    print("FEAT_DONE", a.out, flush=True); raise SystemExit

# ---- 段 head
ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("dir"); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--load", default="")
ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--layers", default="14,18"); ap.add_argument("--d", type=int, default=128); ap.add_argument("--tag", default="")   # 学習量の確かめ: --frac で学習の画を減らす(step 数は同じ = 周を 1/frac 倍)
a = ap.parse_args(); S = a.dir
if not a.load:
    QP = np.load(f"{S}/tr_qp.npy"); QT = np.load(f"{S}/tr_qt.npy"); K = torch.from_numpy(np.load(f"{S}/tr_k.npy")); Y = np.load(f"{S}/tr_y.npy"); HT = Y[:, 4] > 0
    print(f"学習 {len(QP)} 枚(置く点 {int(HT.sum())})問い {QP.shape} 鍵 {tuple(K.shape)}", flush=True)
g = 14; cc = (torch.arange(g, dtype=torch.float32) + .5) / g * 128
GR = torch.stack(torch.meshgrid(cc, 128 - cc, indexing="ij"), -1).reshape(-1, 2).to(dev)   # 各トークンの中心 (行, 列)[px](Qwen が見るのは raw[::-1, ::-1]、jevq3.py と同じ対応)
EVS = sorted(f[len(S) + 4:-7] for f in glob.glob(f"{S}/ev_*_qp.npy"))
EV = {d: (np.load(f"{S}/ev_{d}_qp.npy"), np.load(f"{S}/ev_{d}_qt.npy"), torch.from_numpy(np.load(f"{S}/ev_{d}_k.npy")), np.load(f"{S}/ev_{d}_y.npy"), json.load(open(f"{S}/ev_{d}_meta.json"))) for d in EVS}


class Ptr(torch.nn.Module):   # jevq3.py (d) と同じ
    def __init__(s, dq, dk, d=128):
        super().__init__(); s.q = torch.nn.Sequential(torch.nn.Linear(dq, 256), torch.nn.GELU(), torch.nn.Linear(256, d)); s.k = torch.nn.Sequential(torch.nn.Linear(dk, 256), torch.nn.GELU(), torch.nn.Linear(256, d)); s.o = torch.nn.Linear(2 * d, 2); s.t = torch.nn.Parameter(torch.tensor(3.))

    def forward(s, q, k):
        qq = s.q(q); kk = s.k(k); lg = s.t.exp() * torch.einsum("bd,bnd->bn", F.normalize(qq, dim=-1), F.normalize(kk, dim=-1)); w = torch.softmax(lg, -1)
        return lg, w @ GR + 6 * torch.tanh(s.o(torch.cat([qq, torch.einsum("bn,bnd->bd", w, kk)], -1)))


def fit(Q, sel, ycol, kq, tag):   # Q [N, len(LQ), D] のうち層 kq・sel の行で学習 → 予測する関数
    ix0 = np.nonzero(sel)[0]; ne = int(round(a.epochs / a.frac))
    if a.frac < 1: ix0 = np.sort(np.random.RandomState(0).choice(ix0, int(len(ix0) * a.frac), replace=False))
    X = torch.tensor(Q[ix0, kq]).float(); mu, sd = X.mean(0), X.std(0) + 1e-6; X = ((X - mu) / sd).to(dev); Yd = torch.tensor(Y[ix0][:, ycol]).float().to(dev)
    sub = K[ix0[:2000], 0].float(); km, ks = sub.mean((0, 1)).to(dev), (sub.std((0, 1)) + 1e-6).to(dev); kb = lambda ii: (K[ii, 0].to(dev).float() - km) / ks
    net = Ptr(X.shape[1], K.shape[3], a.d).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); nb = (len(X) + 63) // 64; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=ne * nb, pct_start=.05); t0 = time.time()
    for ep in range(ne):
        net.train(); pm = torch.randperm(len(X)); tot = 0.
        for j in range(0, len(X), 64):
            b = pm[j:j + 64]; lg, p = net(X[b.to(dev)], kb(ix0[b.numpy()])); tg = torch.softmax(-((GR[None] - Yd[b.to(dev)][:, None]) ** 2).sum(-1) / (2 * 5.0 ** 2), -1)
            loss = -(tg * F.log_softmax(lg, -1)).sum(-1).mean() + F.smooth_l1_loss(p / 128, Yd[b.to(dev)] / 128, beta=.02) * 20; opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        if (ep + 1) % max(10, ne // 4) == 0: print(f"  {tag} ep {ep + 1}/{ne} loss {tot / nb:.3f} {time.time() - t0:.0f}秒", flush=True)
    st = dict(mu=mu, sd=sd, km=km.cpu(), ks=ks.cpu()); pr = mkpred(net, st, kq); it = ix0[:1500]; E = np.hypot(*(pr(Q[it], K[it])[:, :2] - Y[it][:, ycol]).T)
    print(f"  {tag} 学習 {len(ix0)} 枚 × {ne} 周・学習の画の誤差 中央 {np.median(E):.1f}px 8px 超 {(E > 8).mean():.3f}", flush=True); return pr, net, st


def mkpred(net, st, kq):
    net.eval(); mu, sd, km, ks = st["mu"], st["sd"], st["km"].to(dev), st["ks"].to(dev)

    def pred(Qe, Ke):
        o = []   # 列 0,1 = 点(行, 列)・2 = 指す分布の最大の確率・3 = 分布のエントロピー(確かさの目安。生成と頭のどちらを採るかの材料)
        with torch.no_grad():
            for j in range(0, len(Qe), 256):
                lg, p_ = net(((torch.tensor(Qe[j:j + 256, kq]).float() - mu) / sd).to(dev), (Ke[j:j + 256, 0].to(dev).float() - km) / ks); w = torch.softmax(lg, -1); o.append(torch.cat([p_, w.max(-1).values[:, None], -(w * (w + 1e-9).log()).sum(-1, keepdim=True)], 1))
        return torch.cat(o).cpu().numpy()
    return pred


f3 = lambda E: f"中央 {np.median(E):.1f}cm 3cm 以内 {(E < 3).mean():.2f} 6cm 超 {int((E > 6).sum())}({(E > 6).mean():.2f})20cm 超 {int((E > 20).sum())}" if len(E) else "n 0"
OUT = {}
for kq, lq in enumerate(LQ):
    if str(lq) not in a.layers.split(","): continue
    if a.load:   # 学習済みの頭を読むだけ(別の確かめの画へ当てる)
        Hd = torch.load(f"{a.load}/head_L{lq}.pt", weights_only=False, map_location="cpu"); netp = Ptr(Hd["stp"]["mu"].shape[0], Hd["stp"]["km"].shape[0]).to(dev); netp.load_state_dict(Hd["pick"]); nett = Ptr(Hd["stt"]["mu"].shape[0], Hd["stt"]["km"].shape[0]).to(dev); nett.load_state_dict(Hd["place"])
        pp = mkpred(netp, Hd["stp"], kq); pt = mkpred(nett, Hd["stt"], kq)
    else:
        pp, netp, stp = fit(QP, np.ones(len(QP), bool), [0, 1], kq, f"掴む 層 {lq}"); pt, nett, stt = fit(QT, HT, [2, 3], kq, f"置く 層 {lq}")
        torch.save(dict(pick=netp.state_dict(), place=nett.state_dict(), stp=stp, stt=stt, lq=lq, lk=LK[0]), f"{S}/head_L{lq}{a.tag}.pt")
    for d in EVS:
        Qp, Qt, Ke, Ye, M = EV[d]; P1 = pp(Qp, Ke); P2 = pt(Qt, Ke); rows = []
        for i, m in enumerate(M):
            CM = np.array(m["cm"]); g1 = d3("pick", m["ans"]); g2 = d3("place", m["ans"]); r = dict(f=m["f"], d=d, ga=m["row"]["a"], gb=m["row"]["b"], tin=m["row"]["tin"], ja=None, jb=None)
            gp = lambda g_: np.array([g_[1] / 1000 * 128, 127 - g_[0] / 1000 * 128])   # 生成の答え → (行, 列)
            r["y"] = [float(v) for v in Ye[i]]; r["jp"] = [float(v) for v in P1[i]]; r["jt"] = [float(v) for v in P2[i]]; r["gp"] = [float(v) for v in gp(g1)] if g1 else None; r["gt"] = [float(v) for v in gp(g2)] if g2 else None; r["gz"] = [g1[2] if g1 else None, g2[2] if g2 else None]
            if g1: r["gapx"] = float(np.hypot(*(gp(g1) - Ye[i, :2])))
            if g2 and Ye[i, 4] > 0: r["gbpx"] = float(np.hypot(*(gp(g2) - Ye[i, 2:4]))); r["jbpx"] = float(np.hypot(*(P2[i, :2] - Ye[i, 2:4])))
            if g1: pk = back(P1[i, 0], P1[i, 1], g1[2] / 1000, CM); r["ja"] = 99. if pk is None else float(np.linalg.norm((pk - np.array(m["wobj"]))[:2])) * 100; r["japx"] = float(np.hypot(*(P1[i, :2] - Ye[i, :2])))
            if m["wtgt"] is not None and Ye[i, 4] > 0 and g2: pl = back(P2[i, 0], P2[i, 1], g2[2] / 1000, CM); r["jb"] = 99. if pl is None else float(np.linalg.norm((pl - np.array(m["wtgt"]))[:2])) * 100
            rows.append(r)
        A = [r for r in rows if r["ja"] is not None]; B = [r for r in rows if r["jb"] is not None and r["gb"] is not None]
        ga = np.array([r["ga"] for r in A]); ja = np.array([r["ja"] for r in A]); gb = np.array([r["gb"] for r in B]); jb = np.array([r["jb"] for r in B])
        print(f"層 {lq} {d}: 掴む n {len(A)} 生成 {f3(ga)} → 頭 {f3(ja)} | 対 3cm 内へ {int(((ga >= 3) & (ja < 3)).sum())} 外へ {int(((ga < 3) & (ja >= 3)).sum())}・6cm 超から戻る {int(((ga > 6) & (ja <= 6)).sum())} 6cm 超へ {int(((ga <= 6) & (ja > 6)).sum())}", flush=True)
        print(f"層 {lq} {d}: 置く n {len(B)} 生成 {f3(gb)} → 頭 {f3(jb)} | 対 3cm 内へ {int(((gb >= 3) & (jb < 3)).sum())} 外へ {int(((gb < 3) & (jb >= 3)).sum())}・6cm 超から戻る {int(((gb > 6) & (jb <= 6)).sum())} 6cm 超へ {int(((gb <= 6) & (jb > 6)).sum())}", flush=True)
        fp = lambda E: f"中央 {np.median(E):.1f}px 4px 超 {int((E > 4).sum())} 8px 超 {int((E > 8).sum())} 25px 超 {int((E > 25).sum())}"
        A = [r for r in rows if "gapx" in r and "japx" in r]; B = [r for r in rows if "gbpx" in r]; ga = np.array([r["gapx"] for r in A]); ja = np.array([r["japx"] for r in A]); gb = np.array([r["gbpx"] for r in B]); jb = np.array([r["jbpx"] for r in B])
        print(f"層 {lq} {d} 画素: 掴む n {len(A)} 生成 {fp(ga)} → 頭 {fp(ja)}(8px 超から戻る {int(((ga > 8) & (ja <= 8)).sum())} 8px 超へ {int(((ga <= 8) & (ja > 8)).sum())})| 置く n {len(B)} 生成 {fp(gb)} → 頭 {fp(jb)}(8px 超から戻る {int(((gb > 8) & (jb <= 8)).sum())} 8px 超へ {int(((gb <= 8) & (jb > 8)).sum())})", flush=True)
        OUT[f"L{lq}_{d}"] = rows
json.dump(OUT, open(f"{S}/jev8_rows{a.tag}.json", "w")); print("JEV8_DONE", S, flush=True)
