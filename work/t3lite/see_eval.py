#!/usr/bin/env python3
"""★ 11/06 see の試験(元課題ごと学習に無い例)。比べる相手 = 学習データの種類別の平均を答える定数(baseline)。止める判断に使う。
   usage: see_eval.py <モデル> [--adapter dir] [--data work/t3lite/see_ds] [--split test] [--n 300] [--out json]"""
import argparse, json, os, sys, time
from collections import Counter
import numpy as np, torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
sys.path.insert(0, os.path.dirname(__file__))
from see_q import imgs, question, parse
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--adapter"); ap.add_argument("--data", default="work/t3lite/see_ds"); ap.add_argument("--split", default="test"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--out")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps"; dt = torch.bfloat16 if dev == "cuda" else torch.float32
proc = AutoProcessor.from_pretrained(a.model); model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dt).to(dev)
if a.adapter: model = PeftModel.from_pretrained(model, a.adapter)
model.eval(); ex = [json.loads(l) for l in open(f"{a.data}/{a.split}.jsonl")][:a.n]
trn = [json.loads(l) for l in open(a.data + "/train.jsonl")]
mean = {k: np.mean([e["at"] for e in trn if e["kind"] == k], 0) for k in ("close", "open", "done")}
out = []; t0 = time.time()
for e in ex:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": question(e["ins"], e["eef"], e["yaw"], e["finger"])}]}]
    x = proc(text=[proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)], images=imgs(a.data, e["id"]), return_tensors="pt").to(dev)
    with torch.no_grad(): g = model.generate(**x, max_new_tokens=40, do_sample=False)
    s = proc.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True); r = parse(s)
    out.append(dict(id=e["id"], ph=e["ph"], gt=e["kind"], text=s, kind=r and r["kind"], grip=r and r["grip"], gt_grip=e["grip"], err=None if not r else float(np.linalg.norm(np.array(r["at"]) - e["at"]) * 100), via=None if not r else float(np.linalg.norm(np.array(r["via"]) - e["via"]) * 100), base=float(np.linalg.norm(mean[e["kind"]] - e["at"]) * 100), dist=float(np.linalg.norm(e["at"]) * 100), yawerr=None if not r else abs(r["dyaw"] - e["dyaw"])))
ok = [o for o in out if o["err"] is not None]; pc = lambda v: np.round(np.percentile(v, [25, 50, 75]), 1).tolist() if len(v) else None
print(f"例 {len(ex)} 読めた {len(ok)} {(time.time() - t0) / len(ex):.2f}秒/例")
print("種類の正解率", round(np.mean([o['kind'] == o['gt'] for o in ok]), 3), " grip の正解率", round(np.mean([o['grip'] == o['gt_grip'] for o in ok]), 3), Counter(o["kind"] for o in ok))
for ph in ("all", "far", "near", "far2", "near2", "after"):
    u = [o for o in ok if ph == "all" or o["ph"] == ph]
    if u: print(f"{ph:6s} {len(u):3d} at 誤差 cm {pc([o['err'] for o in u])} 定数 {pc([o['base'] for o in u])} 距離 {pc([o['dist'] for o in u])} via {pc([o['via'] for o in u])} yaw {pc([o['yawerr'] for o in u])} 種類 {np.mean([o['kind'] == o['gt'] for o in u]):.2f} grip {np.mean([o['grip'] == o['gt_grip'] for o in u]):.2f}")
if a.out: json.dump(out, open(a.out, "w"), ensure_ascii=False)
print("SEE_EVAL_DONE")
