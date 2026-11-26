#!/usr/bin/env python3
"""★ 11/04 v4: Qwen に「手先を閉じる位置と向き・開く位置」を答えさせる LoRA(ユーザーの指示→ 物の中心へ降りると指が縁に乗り空を掴む 52/80)。
   正解は手本から: 初めて閉じる手の手先の位置・向き(軸角)、次に開く手の手先の位置。画像は最初の 1 コマを 180° 回して 448。
   usage: vlm_ft4.py <モデル> <出力> --mix M --groups G [--epochs 1] [--limit-time 秒]"""
import argparse, json, math, sys, time, random
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import t3lite
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, get_peft_model
QUESTION = lambda ins: (f"The robot must do this task: \"{ins}\". Give the gripper pose to close on the first object, and the gripper position to release it. "
                        "Answer only JSON, millimeters and milliradians in world coordinates: {\"close\": [x, y, z], \"rot\": [a, b, c], \"open\": [x, y, z]}.")


def one(args):
    f, ei, _, fix = args
    try:
        d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"])); st = np.asarray(d[f"state_{ei}"], np.float32); ac = np.asarray(d[f"action_{ei}"], np.float32)
        cl = np.where(ac[:, 6] > 0)[0]
        if not len(cl) or cl[0] < 5:
            return None
        c = int(cl[0]); op = np.where(ac[c:, 6] < 0)[0]; o = c + int(op[0]) if len(op) else len(st) - 1
        s8 = t3lite.state8(st[c]); ins = m.get("instruction", ""); ins = fix.get(ins, ins)
        im = t3lite._frames(d[f"front_{ei}"], [0])[0]
        ans = json.dumps({"close": [round(float(v) * 1000) for v in st[c, :3]], "rot": [round(float(v) * 1000) for v in s8[3:6]], "open": [round(float(v) * 1000) for v in st[o, :3]]})
        return np.ascontiguousarray(im[::-1, ::-1]), ins, ans
    except Exception:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--mix"); ap.add_argument("--groups", default="t3grid,t3r2,t3lang")
    ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--r", type=int, default=16); ap.add_argument("--accum", type=int, default=4); ap.add_argument("--stop-at", type=int, default=0, help="epoch 秒。過ぎたら保存して抜ける")
    a = ap.parse_args(); a.stride = 3; a.limit = 0
    fix = json.load(open("/work/kit/work/evalcfg/r3_instr_fix.json")); items = t3lite.build_items(a)
    with ProcessPoolExecutor(8) as ex:
        ex_ = [r for r in ex.map(one, [(f, e, s, fix) for f, e, s in items], chunksize=16) if r is not None]
    print(f"学習の例 {len(ex_)} / {len(items)}", flush=True)
    print("例:", ex_[0][1][:70], ex_[0][2], flush=True)
    proc = AutoProcessor.from_pretrained(a.model)
    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda()
    m = get_peft_model(m, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules="all-linear"))
    def batch(img, ins, ans):
        im = Image.fromarray(img).resize((448, 448))
        p = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION(ins)}]}], add_generation_prompt=True, enable_thinking=False)
        x = proc(text=[p + ans + "<|im_end|>"], images=[im], return_tensors="pt"); n = proc(text=[p], images=[im], return_tensors="pt")["input_ids"].shape[1]
        y = x["input_ids"].clone(); y[:, :n] = -100; x["labels"] = y
        x = {k: v.cuda() for k, v in x.items()}; x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
        return x
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    tot = int(a.epochs * len(ex_)) // a.accum; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, tot) / tot)))
    random.Random(0).shuffle(ex_); m.train(); step = 0; run = 0.0; t0 = time.time(); i = 0; stop = False
    while step < tot and not stop:
        img, ins, ans = ex_[i % len(ex_)]; i += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(**batch(img, ins, ans)).loss / a.accum
        loss.backward(); run += loss.item()
        if i % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(); step += 1
            if step % 100 == 0:
                print(f"  step {step}/{tot} loss {run / 100:.4f} {(time.time() - t0) / step:.1f}秒/step", flush=True); run = 0.0
            if a.stop_at and time.time() > a.stop_at:
                stop = True
    m.save_pretrained(a.out); print("FT_DONE", a.out, flush=True)
