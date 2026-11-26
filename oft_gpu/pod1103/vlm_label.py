#!/usr/bin/env python3
"""★ 11/04 A: 位置当ての LoRA(4B)で、配合の各手本の最初の画面に「掴む位置・置く位置」を付ける。学習の目標を本番と同じ当て方で作る(誤差の出方が揃う)。
   出力 <out>/<feats>.goalpx.npy: (手本の数, 5) = 掴む x・y、置く x・y(180° 回した画像の 0〜1)、置く位置の有無。番号は t3lite.build_items と同じ(特徴の ep)。答えが読めない手本は NaN。
   usage: vlm_label.py --mix M --out O --adapter A [--batch 16]"""
import argparse, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import t3lite
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
ap = argparse.ArgumentParser(); ap.add_argument("--mix"); ap.add_argument("--out"); ap.add_argument("--adapter"); ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--groups", default="t3grid,t3r2,t3lang"); ap.add_argument("--feats", default="feats.pt"); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--instr-fix", default="/work/kit/work/evalcfg/r3_instr_fix.json")
a = ap.parse_args(); a.stride = 3; a.limit = 0
fix = json.load(open(a.instr_fix)); items = t3lite.build_items(a)
proc = AutoProcessor.from_pretrained(a.model); proc.tokenizer.padding_side = "left"
m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).cuda(); m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload().eval()
Q = lambda ins: (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
                 "Answer only JSON: {\"object\": <name>, \"pick\": [x, y], \"place\": [x, y] or null}.")
def first(it):
    f, ei, _ = it
    try:
        d = np.load(f, allow_pickle=True); mt = json.loads(str(d["meta"])); ins = mt.get("instruction", ""); ins = fix.get(ins, ins)
        im = t3lite._frames(d[f"front_{ei}"], [0])[0]
        return Image.fromarray(np.ascontiguousarray(im[::-1, ::-1])).resize((448, 448)), ins
    except Exception:
        return None
G = np.full((len(items), 5), np.nan, np.float32); t0 = time.time(); ok = 0
def pt(ans, key):
    g = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
    return (float(g.group(1)) / 1000, float(g.group(2)) / 1000) if g else None
with ThreadPoolExecutor(8) as ex:
    for s in range(0, len(items), a.batch):
        idx = list(range(s, min(s + a.batch, len(items)))); rs = list(ex.map(first, [items[i] for i in idx]))
        keep = [(i, r) for i, r in zip(idx, rs) if r is not None]
        if not keep:
            continue
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q(r[1])}]}], add_generation_prompt=True, enable_thinking=False) for _, r in keep]
        x = proc(text=texts, images=[r[0] for _, r in keep], return_tensors="pt", padding=True).to("cuda"); x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
        with torch.no_grad():
            o = m.generate(**x, max_new_tokens=60, do_sample=False)
        for (i, _), ans in zip(keep, proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
            p, q = pt(ans, "pick"), pt(ans, "place")
            if p:
                G[i] = [p[0], p[1], q[0] if q else 0, q[1] if q else 0, 1.0 if q else 0.0]; ok += 1
        if (s // a.batch) % 25 == 0:
            print(f"  {s + len(idx)}/{len(items)}・答え {ok}・{(time.time() - t0) / (s + len(idx)):.2f} 秒/枚", flush=True)
np.save(Path(a.out) / (a.feats + ".goalpx.npy"), G); print(f"LABEL_DONE 答え {ok}/{len(items)}・掴む位置の平均 {np.nanmean(G[:, :2], 0).round(3).tolist()}", flush=True)
