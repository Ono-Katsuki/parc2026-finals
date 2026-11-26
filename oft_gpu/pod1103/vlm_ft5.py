#!/usr/bin/env python3
"""★ 11/04 v5: Qwen が 8 手ごとに「今の画面から次にどこへ何 mm 動くか・向き・開閉」を答える(絶対座標は 13.7cm 外れる → 相対なら近づくほど誤差が縮む)。主指令が学習済みモデルになる。
   正解: 手本の各コマで、次にグリッパの指令が変わる手(無ければ最後)の手先 − 今の手先、その向きの軸角、今の開閉。入力は正面 448・手首 224(180° 回す)+ 指の開き。
   usage: vlm_ft5.py <モデル> <出力> --mix M --init-adapter A --frames 3 --stop-at 秒"""
import argparse, json, math, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import t3lite
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
def Q(ins, gq):
    return (f"The robot must do this task: \"{ins}\". The fingers are {'closed on something' if gq < 0.03 else 'open'}. From these front and wrist camera views, give the next gripper move. "
            "Answer only JSON, millimeters and milliradians: {\"move\": [dx, dy, dz], \"rot\": [a, b, c], \"grip\": \"open\" or \"close\"}.")
def one(args):
    f, ei, _, fix, k, seed = args
    try:
        d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"])); st = np.asarray(d[f"state_{ei}"], np.float32); ac = np.asarray(d[f"action_{ei}"], np.float32); T = len(st)
        ins = m.get("instruction", ""); ins = fix.get(ins, ins) or "do the task"
        rng = random.Random(seed); ts = sorted(rng.randrange(0, max(1, T - 2)) for _ in range(k))
        fr, wr = t3lite._frames(d[f"front_{ei}"], ts), t3lite._frames(d[f"wrist_{ei}"], ts); out = []
        for t in ts:
            if t not in fr or t not in wr: continue
            g = ac[t, 6] > 0; ch = np.where((ac[t:, 6] > 0) != g)[0]; e = t + int(ch[0]) if len(ch) else T - 1
            mv = (st[e, :3] - st[t, :3]) * 1000; rot = t3lite.state8(st[e])[3:6] * 1000
            ans = json.dumps({"move": [round(float(v)) for v in mv], "rot": [round(float(v)) for v in rot], "grip": "close" if g else "open"})
            out.append((fr[t][::-1, ::-1].copy(), wr[t][::-1, ::-1].copy(), ins, float(st[t, 7]), ans))
        return out
    except Exception:
        return []
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--mix"); ap.add_argument("--groups", default="t3grid,t3r2,t3lang"); ap.add_argument("--init-adapter", default=""); ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--accum", type=int, default=4); ap.add_argument("--stop-at", type=int, default=0)
    a = ap.parse_args(); a.stride = 3; a.limit = 0
    fix = json.load(open("/work/kit/work/evalcfg/r3_instr_fix.json")); items = t3lite.build_items(a); ex = []
    with ProcessPoolExecutor(8) as pe:
        for r in pe.map(one, [(f, e, s, fix, a.frames, i) for i, (f, e, s) in enumerate(items)], chunksize=16): ex += r
    random.Random(0).shuffle(ex); print(f"学習の例 {len(ex)}", flush=True); print("例:", ex[0][2][:60], ex[0][4], flush=True)
    proc = AutoProcessor.from_pretrained(a.model)
    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda()
    m = PeftModel.from_pretrained(m, a.init_adapter, is_trainable=True)
    def batch(f, w, ins, gq, ans):
        ims = [Image.fromarray(f).resize((448, 448)), Image.fromarray(w).resize((224, 224))]
        p = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": Q(ins, gq)}]}], add_generation_prompt=True, enable_thinking=False)
        x = proc(text=[p + ans + "<|im_end|>"], images=ims, return_tensors="pt"); n = proc(text=[p], images=ims, return_tensors="pt")["input_ids"].shape[1]
        y = x["input_ids"].clone(); y[:, :n] = -100; x["labels"] = y
        x = {k: v.cuda() for k, v in x.items()}; x["pixel_values"] = x["pixel_values"].to(torch.bfloat16); return x
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    tot = max(200, int((a.stop_at - time.time()) / 3.0)) if a.stop_at else len(ex) // a.accum
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, tot) / tot)))
    m.train(); step = 0; run = 0.0; t0 = time.time(); i = 0
    while step < tot:
        e = ex[i % len(ex)]; i += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(**batch(*e)).loss / a.accum
        loss.backward(); run += loss.item()
        if i % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(); step += 1
            if step % 100 == 0: print(f"  step {step}/{tot} loss {run / 100:.4f} {(time.time() - t0) / step:.1f}秒/step", flush=True); run = 0.0
            if a.stop_at and time.time() > a.stop_at: break
    m.save_pretrained(a.out); print("FT_DONE", a.out, flush=True)
