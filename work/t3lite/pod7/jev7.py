"""★ 11/20 Pod 用 Jev 化(ユーザーの指示): Qwen に点を文字で「生成」させず、絵と指示文を 1 回だけ読ませた途中の層の隠れ状態から
   小さい頭で 掴む点・置く点・高さ を読む。11/18 の見極め(jevq3.py (d): 本体凍結・掴む点だけ・「pick: [」まで生成してから読む)は生成 1.6px に並ぶ 1.5px だった。ここで足すもの:
   (1) 生成なし(問いの全トークン + 画像トークンを、学習する 2 本の問い合わせ(掴む・置く)が注意で読む) (2) 置く点と高さ (3) 全重ねの画 (4) --train-lora で本体の LoRA も一緒に学習。
   頭: 層 L の隠れ状態 → 線形 256 → 2 層の復号器(問い合わせ 2 本)→ 画像トークン 196 個への指し示し(ぼかしラベルの分類)+ トークン内のずれ + 高さ。読み出しは jevq3.py (d) と同じ「重みつき平均 + 6px·tanh」。
   物差しは qv7.py と同じ(本当のカメラ行列で逆投影した水平の誤差 cm・同じ行の形)なので、生成の qv_*.json とそのまま並べられる。答えを出すのは学習した頭だけ(人の規則なし)。
   usage: python jev7.py <モデル> <出力 dir> --lora <LoRA> --data dir,dir,... --eval dir,dir,... [--train-lora] [--epochs 2] [--lr 5e-4] [--lora-lr 1e-4] [--layer 16] [--max-steps 0]
          python jev7.py <モデル> <出力 dir> --lora <LoRA> --eval dir,... --head <head.pt>     (確かめだけ)   印 JEV7_DONE"""
import argparse, glob, json, math, os, random, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
F = torch.nn.functional
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--lora", default=""); ap.add_argument("--data", default=""); ap.add_argument("--eval", default=""); ap.add_argument("--head", default="")
ap.add_argument("--train-lora", action="store_true"); ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--lora-lr", type=float, default=1e-4)
ap.add_argument("--layer", type=int, default=16); ap.add_argument("--accum", type=int, default=4); ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--save-every", type=int, default=500)
a = ap.parse_args(); L = a.layer
dev = "cuda" if torch.cuda.is_available() else "mps"; proc = AutoProcessor.from_pretrained(a.model); IMG = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32)
if a.lora:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.lora, is_trainable=a.train_lora)
    if not a.train_lora: model = model.merge_and_unload()
model = model.to(dev)
if not a.train_lora:
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
CAMS = {k: np.array(v) for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cams.json"))).items()}


def enc(raw, ins):   # policy_server._ask と同じ問い・同じ画の向き(180° 回して 448)
    q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
         "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
    txt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
    im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448))
    return proc(text=[txt], images=[im], return_tensors="pt").to(dev)


def hid(x, grad):
    with torch.set_grad_enabled(grad): h = model(**x, output_hidden_states=True).hidden_states[L][0]
    return h, (x["input_ids"][0] == IMG)


class Head(torch.nn.Module):
    def __init__(s, din, g, d=256):
        super().__init__(); s.ln = torch.nn.LayerNorm(din); s.inp = torch.nn.Linear(din, d); s.typ = torch.nn.Parameter(torch.zeros(2, d)); s.pos = torch.nn.Parameter(torch.zeros(g * g, d)); s.q = torch.nn.Parameter(torch.randn(2, d) * .02)
        s.dec = torch.nn.TransformerDecoder(torch.nn.TransformerDecoderLayer(d, 4, 512, dropout=.1, batch_first=True, norm_first=True), 2)
        s.kq = torch.nn.Linear(d, d); s.kk = torch.nn.Linear(d, d); s.t = torch.nn.Parameter(torch.tensor(3.)); s.o = torch.nn.Linear(2 * d, 3)
        cc = (torch.arange(g).float() + .5) / g * 128   # Qwen が見るのは raw[::-1, ::-1] → 画像トークン (i, j) の中心は pix_rowcol の (行 cc_i, 列 128 - cc_j)(jevq3.py と同じ対応、ft7.py の rc とも同じ)
        s.register_buffer("GR", torch.stack(torch.meshgrid(cc, 128 - cc, indexing="ij"), -1).reshape(-1, 2))

    def forward(s, h, im):   # h [T, din]・im [T](画像トークンの位置)→ 指し示しの logit [2, g²]・点 (行, 列)[px][2, 2]・高さ [m][2]   (0 = 掴む、1 = 置く)
        ii = im.nonzero()[:, 0]; m = s.inp(s.ln(h.float())) + s.typ[im.long()]; m = m.index_add(0, ii, s.pos)
        q = s.dec(s.q[None], m[None])[0]; k = m[ii]
        lg = s.t.exp() * F.normalize(s.kq(q), dim=-1) @ F.normalize(s.kk(k), dim=-1).T; w = torch.softmax(lg, -1); o = s.o(torch.cat([q, w @ k], -1))
        return lg, w @ s.GR + 6 * torch.tanh(o[:, :2]), .9 + .2 * o[:, 2]


def load_train(dirs):   # ft7.py と同じ選び方: 掴む物が画面の内・置き先がカメラの前(画面の外は端へ丸める)
    ex = []; cnt = {}
    for d in dirs:
        n0 = len(ex)
        for f in sorted(glob.glob(d + "/*.npz")):
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = np.asarray(z["image"], np.uint8); H, W = raw.shape[:2]; P_ = m["pix_rowcol"]; W_ = m["world"]; D_ = m.get("pix_depth", {})
            if (H, W) != (128, 128) or "obj" not in P_ or not m["obj_name"] or D_.get("obj", 1.0) <= 0 or not (0 <= P_["obj"][0] < H and 0 <= P_["obj"][1] < W): continue
            if "tgt" in P_ and D_.get("tgt", 1.0) <= 0: continue
            y = lambda k: [min(max(float(P_[k][0]), 0), H - 1), min(max(float(P_[k][1]), 0), W - 1), float(W_[k][2])]
            ex.append((raw, m["instruction"], y("obj"), y("tgt") if "tgt" in W_ and "tgt" in P_ else None))
        cnt[d.rstrip("/").split("/")[-1]] = len(ex) - n0
    print(f"学習の例 {len(ex)} 内訳 {cnt} 置く点つき {sum(e[3] is not None for e in ex)}", flush=True); return ex


def back(r, c, z_, CM):   # qv7.py の d3 と同じ逆投影(u = 列, v = 行)
    u, v = c, r; A = np.array([[CM[0, 0] - u * CM[2, 0], CM[0, 1] - u * CM[2, 1]], [CM[1, 0] - v * CM[2, 0], CM[1, 1] - v * CM[2, 1]]]); b = -np.array([(CM[0, 2] - u * CM[2, 2]) * z_ + CM[0, 3] - u * CM[2, 3], (CM[1, 2] - v * CM[2, 2]) * z_ + CM[1, 3] - v * CM[2, 3]])
    try: return np.r_[np.linalg.solve(A, b), z_]
    except np.linalg.LinAlgError: return None


def evaluate(head, dirs, out):
    head.eval(); was = model.training; model.eval(); ROWS = []; t0 = time.time()
    for D in dirs:
        R = []
        for f in sorted(glob.glob(D + "/*.npz")):
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = np.asarray(z["image"], np.uint8); H, W = raw.shape[:2]; w = m["world"]; P_ = m["pix_rowcol"]
            if "obj" not in w or not m.get("obj_name"): continue
            CM = np.asarray(z["cm"], np.float64) if "cm" in z.files else CAMS[[k for k in ("KITCHEN", "LIVING_ROOM", "STUDY") if k in m["task"]][0]]
            with torch.no_grad(): h, im = hid(enc(raw, m["instruction"]), False); _, p, zz = head(h, im)
            p = p.cpu().numpy().astype(float); zz = zz.cpu().numpy().astype(float); pk = back(p[0, 0], p[0, 1], zz[0], CM); pl = back(p[1, 0], p[1, 1], zz[1], CM)
            e1 = 99. if pk is None else float(np.linalg.norm((pk - np.asarray(w["obj"]))[:2])) * 100; e2 = None if "tgt" not in w else 99. if pl is None else float(np.linalg.norm((pl - np.asarray(w["tgt"]))[:2])) * 100
            apx = float(np.hypot(p[0, 0] - P_["obj"][0], p[0, 1] - P_["obj"][1])); bpx = None if "tgt" not in P_ else float(np.hypot(p[1, 0] - P_["tgt"][0], p[1, 1] - P_["tgt"][1]))
            tin = "tgt" in P_ and 0 <= P_["tgt"][0] < H and 0 <= P_["tgt"][1] < W and m.get("pix_depth", {}).get("tgt", 1.0) > 0
            ans = json.dumps({"pick": [round((W - 1 - p[0, 1]) / W * 1000), round(p[0, 0] / H * 1000), round(zz[0] * 1000)], "place": [round((W - 1 - p[1, 1]) / W * 1000), round(p[1, 0] / H * 1000), round(zz[1] * 1000)]})
            R.append(dict(d=D.rstrip("/").split("/")[-1], f=os.path.basename(f), task=m["task"], cond=m.get("cond", ""), view=m.get("view"), ans=ans, a=e1, b=e2, apx=apx, bpx=bpx, tin=bool(tin),
                          za=abs(zz[0] - float(w["obj"][2])) * 100, zb=None if "tgt" not in w else abs(zz[1] - float(w["tgt"][2])) * 100))
        E1 = np.array([r["a"] for r in R]); E2 = np.array([r["b"] for r in R if r["b"] is not None]); E3 = np.array([r["b"] for r in R if r["b"] is not None and r["tin"]])
        f3 = lambda E: f"n {len(E)} 中央 {np.median(E):.1f}cm 3cm 以内 {(E < 3).mean():.2f} 6cm 超 {(E > 6).mean():.2f} 20cm 超 {(E > 20).mean():.2f}" if len(E) else "n 0"
        zb = [r["zb"] for r in R if r["zb"] is not None]
        print(f"{D.rstrip('/').split('/')[-1]}: 掴む {f3(E1)} | 置く {f3(E2)} | 置く(置き先が画面の内) {f3(E3)} | 画素 掴む 中央 {np.median([r['apx'] for r in R]):.1f}px 高さ 掴む 中央 {np.median([r['za'] for r in R]):.1f}cm 置く {np.median(zb) if zb else 0:.1f}cm | {time.time() - t0:.0f}秒", flush=True); ROWS += R
    json.dump(ROWS, open(out, "w")); head.train(); model.train(was); return ROWS


os.makedirs(a.out, exist_ok=True); EV = [d for d in a.eval.split(",") if d]
if a.head:   # 確かめだけ
    ck = torch.load(a.head, map_location="cpu"); head = Head(ck["din"], ck["g"]).to(dev); head.load_state_dict(ck["sd"]); assert ck["layer"] == L, (ck["layer"], L)
    evaluate(head, EV, a.out + "/qv.json"); print("JEV7_DONE", a.out, flush=True); raise SystemExit
ex = load_train([d for d in a.data.split(",") if d])
h0, im0 = hid(enc(ex[0][0], ex[0][1]), False); g = int(round(float(im0.sum()) ** .5)); assert g * g == int(im0.sum()), int(im0.sum())
head = Head(h0.shape[-1], g).to(dev); print(f"隠れ状態 {tuple(h0.shape)} 層 {L} 画像トークン {g}×{g} 本体の学習 {a.train_lora} 頭のパラメータ {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M", flush=True)
tr = [p for p in model.parameters() if p.requires_grad] if a.train_lora else []
opt = torch.optim.AdamW([{"params": head.parameters(), "lr": a.lr, "weight_decay": .05}] + ([{"params": tr, "lr": a.lora_lr, "weight_decay": 0.}] if tr else []))
tot = a.epochs * len(ex) // a.accum; step = 0; t0 = time.time()
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, tot) / tot)))
if a.train_lora: model.train()
head.train(); stop = False


def save(dst):
    os.makedirs(dst, exist_ok=True); torch.save({"sd": head.state_dict(), "layer": L, "g": g, "din": h0.shape[-1]}, dst + "/head.pt")
    if a.train_lora: model.save_pretrained(dst)


for ep in range(a.epochs):
    random.Random(ep).shuffle(ex); run = np.zeros(3); nr = 0
    for i, (raw, ins, yo, yt) in enumerate(ex):
        h, im = hid(enc(raw, ins), a.train_lora); lg, p, zz = head(h, im); loss = 0.; ys = [yo] + ([yt] if yt is not None else [])
        for j, y in enumerate(ys):
            yy = torch.tensor(y[:2], device=dev); tg = torch.softmax(-((head.GR - yy) ** 2).sum(-1) / (2 * 5.0 ** 2), -1)
            lc = -(tg * F.log_softmax(lg[j], -1)).sum(); lp = F.smooth_l1_loss(p[j] / 128, yy / 128, beta=.02) * 20; lz = F.smooth_l1_loss(zz[j], torch.tensor(y[2], device=dev), beta=.01) * 20
            loss = loss + lc + lp + lz; run += np.array([lc.item(), lp.item(), lz.item()]) / len(ys)
        (loss / a.accum).backward(); nr += 1
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) + tr, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            if step % a.save_every == 0: save(a.out + "_mid")
            if step % 100 == 0 or (a.max_steps and step % 5 == 0) or step == 1:
                print(f"  ep {ep + 1} step {step}/{tot} 分類 {run[0] / nr:.3f} 点 {run[1] / nr:.4f} 高さ {run[2] / nr:.4f} {(time.time() - t0) / step:.2f}秒/step", flush=True); run = np.zeros(3); nr = 0
            if a.max_steps and step >= a.max_steps: stop = True; break
    if stop: break
    if EV and not a.max_steps and ep + 1 < a.epochs: print(f"-- {ep + 1} 周目の後", flush=True); evaluate(head, EV, a.out + f"/qv_ep{ep + 1}.json")
save(a.out); print("FT_DONE", a.out, "step", step, flush=True)
if EV: evaluate(head, EV, a.out + "/qv.json")
print("JEV7_DONE", a.out, flush=True)
