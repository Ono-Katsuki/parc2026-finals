#!/usr/bin/env python3
"""★ 11/04 Qwen3.5 を本体にした VLA(B)。ユーザーの指示。
   画像 2 枚(正面 448・手首 224、どちらも 180° 回す = 正立)+ 指示文 → Qwen(LoRA、画像側も)の最後の隠れ状態 → 問い 1 本の注目 + 状態 8 次元 → MLP → 8 step × 7。損失は L1(t3lite と同じ)。
   データは t3lite と同じ配合(mix の t3grid・t3r2・t3lang、oft_gpu/t3lite.py の build_items・_load_one)。コマの間引きは --stride × GROUPS.json。指示文は r3_instr_fix で補正。
   train: python vla_qwen.py train --mix <配合> --out <dir> --steps N   → <dir>/ckpt_<n>/(adapter + head.pt)・<dir>/final/
   serve: python vla_qwen.py serve --out <dir>/final --port P            (t3lite と同じ /health /reset /act、msgpack)"""
import argparse, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t3lite  # noqa: E402

CHUNK = t3lite.CHUNK


def prompt_of(proc, ins):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": f"The robot must do this task: \"{ins}\". The first image is the front camera, the second is the wrist camera."}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)


def imgs_of(proc, fr, wr):
    from PIL import Image
    f = Image.fromarray(np.ascontiguousarray(fr[::-1, ::-1])).resize((448, 448))
    w = Image.fromarray(np.ascontiguousarray(wr[::-1, ::-1])).resize((224, 224))
    return [f, w]


class Head(torch.nn.Module):
    def __init__(self, d, h=1024):
        super().__init__()
        self.q = torch.nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = torch.nn.MultiheadAttention(d, 8, batch_first=True)
        self.ln = torch.nn.LayerNorm(d)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d + 8, h), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, CHUNK * 7))

    def forward(self, H, mask, s):   # H (B, L, D)、mask (B, L) 有効、s (B, 8) 標準化済み
        q = self.q.expand(len(H), -1, -1)
        a, _ = self.attn(q, H, H, key_padding_mask=~mask)
        return self.mlp(torch.cat([self.ln(a[:, 0]), s], 1))


def load_model(name, dev, adapter=None, r=16, base_adapter=None, last_k=8):
    """★ 11/04 base_adapter = 位置当ての LoRA を焼き込んで固定(目)。LoRA は言語側の最後の last_k 層だけ(勾配が短く 2 倍以上速い)。adapter = 学習済み(サーバ)"""
    import re
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import LoraConfig, PeftModel, get_peft_model
    proc = AutoProcessor.from_pretrained(name); proc.tokenizer.padding_side = "right"
    m = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).to(dev)
    if base_adapter:
        m = PeftModel.from_pretrained(m, base_adapter).merge_and_unload()
    if adapter:
        m = PeftModel.from_pretrained(m, adapter)
    else:
        rx = re.compile(r"language_model\.layers\.(\d+)\.")
        nums = [int(g.group(1)) for n, _ in m.named_modules() if (g := rx.search(n))]; top = max(nums)
        tg = [n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and (g := rx.search(n)) and int(g.group(1)) > top - last_k]
        print(f"言語側 {top + 1} 層のうち最後の {last_k} 層・線形層 {len(tg)} 個に LoRA", flush=True)
        m = get_peft_model(m, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=tg))
        m.print_trainable_parameters()
    return proc, m, m.get_base_model().model


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, proc, mu, sd):
        self.r, self.p, self.mu, self.sd = rows, proc, mu, sd

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        fr, wr, s, a, ins = self.r[i]
        return imgs_of(self.p, fr, wr), prompt_of(self.p, ins), (s - self.mu) / self.sd, a


def collate(proc, b):
    x = proc(text=[t[1] for t in b], images=[im for t in b for im in t[0]], return_tensors="pt", padding=True)
    return x, torch.as_tensor(np.stack([t[2] for t in b]), dtype=torch.float32), torch.as_tensor(np.stack([t[3] for t in b]).reshape(len(b), -1), dtype=torch.float32)


BASE_AD = ""


def save(m, head, mu, sd, name, d):
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(d)
    torch.save({"head": head.state_dict(), "mu": mu, "sd": sd, "model": name, "d": head.q.shape[-1], "base_adapter": BASE_AD}, d / "head.pt")


def train(a):
    global BASE_AD
    BASE_AD = a.base_adapter
    dev = "cuda"; a.groups = "t3grid,t3r2,t3lang"; a.limit = 0
    fix = json.load(open(a.instr_fix))
    items = t3lite.build_items(a); print(f"手本 {len(items)} 本(stride {a.stride})", flush=True)
    rows = []; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(t3lite._load_one, [(f, ei, st, fix) for f, ei, st in items], chunksize=8)):
            if r is None:
                continue
            fr, wr, S, A, ins, _ = r
            rows += [(fr[j], wr[j], S[j], A[j], ins) for j in range(len(S))]
            if (k + 1) % 1000 == 0:
                print(f"  読み込み {k + 1}/{len(items)}・{len(rows)} コマ・{(time.time() - t0) / 60:.0f} 分", flush=True)
    S = np.stack([r[2] for r in rows]); mu, sd = S.mean(0).astype(np.float32), S.std(0).astype(np.float32) + 1e-6
    print(f"コマ {len(rows)}・指示文 {len({r[4] for r in rows})}", flush=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))   # ★ T2 の学習・判定を巻き込まない
    proc, m, core = load_model(a.model, dev, r=a.r, base_adapter=a.base_adapter or None, last_k=a.last_k)
    d = core.config.text_config.hidden_size if hasattr(core.config, "text_config") else core.config.hidden_size
    head = Head(d).to(dev)
    params = [{"params": [p for p in m.parameters() if p.requires_grad], "lr": a.lr}, {"params": head.parameters(), "lr": a.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    dl = torch.utils.data.DataLoader(DS(rows, proc, mu, sd), batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True,
                                     collate_fn=lambda b: collate(proc, b))
    step = 0; run = 0.0; t0 = time.time(); m.train(); head.train()
    while step < a.steps:
        for x, s, y in dl:
            x = {k: v.to(dev) for k, v in x.items()}
            if "pixel_values" in x:
                x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                H = core(**x).last_hidden_state
            pred = head(H.float(), x["attention_mask"].bool(), s.to(dev))
            loss = (pred - y.to(dev)).abs().mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
            opt.step(); sch.step(); step += 1; run += loss.item()
            if step % 100 == 0:
                print(f"  step {step}/{a.steps} L1 {run / 100:.4f} {(time.time() - t0) / step:.2f}秒/step 残り {(a.steps - step) * (time.time() - t0) / step / 60:.0f}分", flush=True); run = 0.0
            if step % a.ckpt == 0 and step < a.steps:
                save(m, head, mu, sd, a.model, f"{a.out}/ckpt_{step}"); print(f"  ckpt {step}", flush=True)
            if step >= a.steps or Path(a.out, "STOP").exists():
                step = a.steps; break
    save(m, head, mu, sd, a.model, f"{a.out}/final"); print("VLA_TRAIN_DONE", flush=True)


def serve(a):
    import msgpack, uvicorn
    from fastapi import FastAPI, Request, Response
    dev = "cuda" if torch.cuda.is_available() else "mps"
    C = torch.load(Path(a.out) / "head.pt", weights_only=False, map_location="cpu")
    proc, m, core = load_model(C["model"], dev, adapter=a.out, base_adapter=C.get("base_adapter") or None); m.eval()
    head = Head(C["d"]).to(dev); head.load_state_dict(C["head"]); head.eval()
    mu, sd = C["mu"], C["sd"]; st = {"ins": "", "q": []}
    fix = json.load(open(a.instr_fix)) if a.instr_fix and Path(a.instr_fix).exists() else {}
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/reset")
    async def reset(request: Request):
        b = await request.body(); ins = json.loads(b).get("instruction", "") if b else ""
        st["ins"] = fix.get(ins, ins); st["q"] = []
        return {"status": "ok"}

    @app.post("/act")
    async def act(request: Request):
        raw = msgpack.unpackb(await request.body(), raw=False)
        o = {k: np.frombuffer(v["data"], dtype=np.dtype(v["dtype"])).reshape(v["shape"]) for k, v in raw.items()}
        if not st["q"]:
            s9 = np.concatenate([np.asarray(o["robot0_eef_pos"], np.float32).reshape(3), np.asarray(o["robot0_eef_quat"], np.float32).reshape(4), np.asarray(o["robot0_gripper_qpos"], np.float32).reshape(2)])
            s = (t3lite.state8(s9) - mu) / sd
            x = proc(text=[prompt_of(proc, st["ins"])], images=imgs_of(proc, np.asarray(o["agentview_image"], np.uint8), np.asarray(o["robot0_eye_in_hand_image"], np.uint8)), return_tensors="pt", padding=True)
            x = {k: v.to(dev) for k, v in x.items()}
            x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                H = core(**x).last_hidden_state
            with torch.no_grad():
                y = head(H.float(), x["attention_mask"].bool(), torch.as_tensor(s[None], dtype=torch.float32).to(dev)).view(CHUNK, 7).cpu().numpy()
            y[:, :6] = np.clip(y[:, :6], -1, 1); y[:, 6] = np.where(y[:, 6] > 0, 1.0, -1.0)
            st["q"] = list(y)
        return Response(content=msgpack.packb({"data": np.asarray(st["q"].pop(0), np.float32).tobytes()}, use_bin_type=True), media_type="application/x-msgpack")

    print(f"VLA サーバ ポート {a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "serve"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--mix", default="/work/t3mix/mix"); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=9); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--ckpt", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--lr-head", type=float, default=5e-4); ap.add_argument("--r", type=int, default=16); ap.add_argument("--gpu-gb", type=float, default=30); ap.add_argument("--base-adapter", default="", help="位置当ての LoRA(焼き込んで固定)"); ap.add_argument("--last-k", type=int, default=8)
    ap.add_argument("--instr-fix", default="/work/kit/work/evalcfg/r3_instr_fix.json"); ap.add_argument("--port", type=int, default=8700)
    a = ap.parse_args()
    {"train": train, "serve": serve}[a.cmd](a)
