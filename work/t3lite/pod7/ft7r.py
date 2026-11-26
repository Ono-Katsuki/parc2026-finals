"""★ 11/20 Pod 用: Qwen3.5-0.8B の点の LoRA を全重ねの画(cam_gen7 の c7_all)で続きから学習する。work/t3lite/vlm_ft5.py と同じ問い・同じ答えの形・同じ最適化(accum 4・cos・warmup 20)。
   違い: (1) CUDA でも重みは fp32(vlm_ft5.py は cuda で bf16 = fp32 の親が無く更新が丸めで消える既知の罠)。(2) 置き先が画面の外のときは画面の端へ丸める(gt_view.py = robosuite の proj と同じ)、
        置き先がカメラの後ろ(奥行き ≤ 0)の例は使わない。(3) --max-steps(ベンチ用)・--save-every。置き場はそのまま全部読む(リプレイの選抜は Mac 側で済ませて送る)。
   usage: python ft7.py <モデル> <出力 dir> --resume <LoRA> --data dir,dir,... [--epochs 1] [--lr 1e-4] [--max-steps 0]   印 FT_DONE"""
import argparse, glob, json, math, os, random, re, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--r", type=int, default=16)
ap.add_argument("--accum", type=int, default=4); ap.add_argument("--data", required=True); ap.add_argument("--resume", default="")
ap.add_argument("--skip-steps", type=int, default=0); ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--save-every", type=int, default=500)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps"
proc = AutoProcessor.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32).to(dev)
if a.resume:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.resume, is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules="all-linear"))
model.print_trainable_parameters()
print("重みの型", next(p for p in model.parameters() if p.requires_grad).dtype, dev, flush=True)


def name_of(o):
    return re.sub(r"_\d+$", "", o).replace("akita_", "").replace("_", " ")


def question(ins):   # policy_server._ask と同じ文
    return (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
            "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")


ex = []; cnt = {}; OFF = os.environ.get("FT_OFF") == "1"
for d in a.data.split(","):
    n0 = len(ex)
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]; P_ = m["pix_rowcol"]; W_ = m["world"]; D_ = m.get("pix_depth", {})
        if "obj" not in P_ or not m["obj_name"] or D_.get("obj", 1.0) <= 0: continue
        if not (0 <= P_["obj"][0] < H and 0 <= P_["obj"][1] < W) and not (OFF and -H / 2 <= P_["obj"][0] < H * 1.5 and -W / 2 <= P_["obj"][1] < W * 1.5): continue   # ★ 11/20 FT_OFF=1: 物が画面の外(半画面まで)の画も捨てずに、外の座標のまま教える(全重ねの通しで掴む点の大外し 15 本中 13 本が「物が画面の外」・学習は 1 枚も見ていなかった)
        if "tgt" in P_ and D_.get("tgt", 1.0) <= 0: continue
        lo, hi = (-W / 2, W * 1.5 - 1) if OFF else (0, W - 1)
        rc = lambda k: [round((W - 1 - min(max(P_[k][1], lo), hi)) / W * 1000), round(min(max(P_[k][0], lo), hi) / H * 1000), round(float(W_[k][2]) * 1000)]   # 180° 回した画面の列・行、高さ
        ans = json.dumps({"object": name_of(m["obj_name"]), "pick": rc("obj"), "place": rc("tgt") if "tgt" in W_ and "tgt" in P_ else None})
        ex.append((np.ascontiguousarray(raw[::-1, ::-1]), m["instruction"], ans))
    cnt[d.rstrip("/").split("/")[-1]] = len(ex) - n0
print(f"学習の例 {len(ex)} 内訳 {cnt}", flush=True); print("例:", ex[0][1], "→", ex[0][2], flush=True)


def batch_of(img, ins, ans):
    im = Image.fromarray(img).resize((448, 448))
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question(ins)}]}]
    p_txt = proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    full = p_txt + ans + "<|im_end|>"
    x = proc(text=[full], images=[im], return_tensors="pt")
    n_p = proc(text=[p_txt], images=[im], return_tensors="pt")["input_ids"].shape[1]
    lab = x["input_ids"].clone(); lab[:, :n_p] = -100
    x["labels"] = lab
    return {k: v.to(dev) for k, v in x.items()}


tr = [p for p in model.parameters() if p.requires_grad]; w0 = torch.cat([p.detach().flatten()[:2000].clone() for p in tr[:40]])
opt = torch.optim.AdamW(tr, lr=a.lr, weight_decay=0.0)
tot = a.epochs * len(ex) // a.accum; step = 0; t0 = time.time()
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * min(1.0, (s - a.skip_steps + 1) / 20 if a.skip_steps else 1.0) * 0.5 * (1 + math.cos(math.pi * min(s, tot) / tot)))
model.train(); stop = False
for _ in range(a.skip_steps): sched.step()   # ★ 11/23 続きから: 学習率の曲線を skip-steps まで進める(始めの 20 step は慣らし)
for ep in range(a.epochs):
    random.Random(ep).shuffle(ex); run = 0.0
    for i, (img, ins, ans) in enumerate(ex):
        if step < a.skip_steps:   # ★ 続きから: 同じ並びを空回しして、止めた step の次の例から始める
            if (i + 1) % a.accum == 0: step += 1
            continue
        loss = model(**batch_of(img, ins, ans)).loss / a.accum
        loss.backward(); run += loss.item()
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(tr, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            if step % a.save_every == 0: model.save_pretrained(a.out + "_mid")
            if step % 20 == 0 and dev == "mps": torch.mps.empty_cache()   # ★ Mac: 長さの違う例でたまる MPS の置き場を返す(swap が 2GB/時 で増えた)
            if step % 25 == 0 or (a.max_steps and step <= a.max_steps and step % 5 == 0) or step == 1:
                mv = float((torch.cat([p.detach().flatten()[:2000] for p in tr[:40]]) - w0).abs().mean())   # 重みが本当に動いているか(bf16 の罠の見張り)
                print(f"  ep {ep + 1} step {step}/{tot} loss {run / 25:.4f} {(time.time() - t0) / max(1, step - a.skip_steps):.2f}秒/step 動き {mv:.2e}", flush=True); run = 0.0
            if a.max_steps and step >= a.max_steps: stop = True; break
    if stop: break
model.save_pretrained(a.out)
print("FT_DONE", a.out, "step", step, flush=True)
