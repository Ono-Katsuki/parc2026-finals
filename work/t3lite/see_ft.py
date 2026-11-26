#!/usr/bin/env python3
"""★ 11/06 see の LoRA(vlm_ft.py と同じ作り)。--save-every ごとに保存し続きから読める形にはしない(試作)。
   usage: see_ft.py <モデル> <出力> [--data work/t3lite/see_ds] [--n 8000] [--lr 2e-4] [--r 16] [--accum 4] [--save-every 2000]"""
import argparse, json, math, random, sys, time, os
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, get_peft_model
sys.path.insert(0, os.path.dirname(__file__))
from see_q import imgs, question, answer
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--data", default="work/t3lite/see_ds"); ap.add_argument("--n", type=int, default=8000); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--r", type=int, default=16); ap.add_argument("--accum", type=int, default=4); ap.add_argument("--save-every", type=int, default=2000)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps"; dt = torch.bfloat16 if dev == "cuda" else torch.float32
proc = AutoProcessor.from_pretrained(a.model); model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dt).to(dev)
model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules="all-linear")); model.print_trainable_parameters()
ex = [json.loads(l) for l in open(a.data + "/train.jsonl")]; random.Random(0).shuffle(ex); ex = ex[:a.n]; print("学習の例", len(ex), flush=True)
def batch_of(e):
    im = imgs(a.data, e["id"]); msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": question(e["ins"], e["eef"], e["yaw"], e["finger"])}]}]
    p = proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False); x = proc(text=[p + answer(e) + "<|im_end|>"], images=im, return_tensors="pt"); n = proc(text=[p], images=im, return_tensors="pt")["input_ids"].shape[1]
    lab = x["input_ids"].clone(); lab[:, :n] = -100; x["labels"] = lab; return {k: v.to(dev) for k, v in x.items()}
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0); tot = len(ex) // a.accum
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, tot) / tot)))
model.train(); run = 0.0; t0 = time.time(); step = 0
for i, e in enumerate(ex):
    loss = model(**batch_of(e)).loss / a.accum; loss.backward(); run += loss.item()
    if (i + 1) % a.accum == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
        if step % 25 == 0: print(f"  例 {i + 1}/{len(ex)} loss {run / 25:.4f} {(time.time() - t0) / (i + 1):.2f}秒/例", flush=True); run = 0.0
    if (i + 1) % a.save_every == 0 and i + 1 < len(ex): model.save_pretrained(f"{a.out}_{i + 1}"); print("保存", i + 1, flush=True)
model.save_pretrained(a.out); print("SEE_FT_DONE", a.out, flush=True)
