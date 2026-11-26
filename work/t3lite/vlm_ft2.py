"""★ 11/04 v2: 掴む位置と置く位置の 2 点(ユーザーの指示)。v1 = 最初に掴む物の枠だけ。
   位置当ての軽いチューニング(ユーザーの指示)。
   学習: work/t3lite/gt_train(t3_train のうち u55 と重ならない 78 課題・sim の投影が正解)。試験は vlm_ground.py --adapter で gt_u40(学習に無い課題)。
   問いは vlm_ground.py と同じ・画像は 180° 回して 448・答えは {"object": 名前, "bbox_2d": 正解の点 ±6px の枠(0〜1000)}。損失は答えの部分だけ。LoRA は全線形層(画像側も)。
   usage: python vlm_ft.py <モデル> <出力 dir> [--epochs 2] [--lr 2e-4] [--r 16]"""
import argparse, glob, json, math, random, re, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--r", type=int, default=16)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--data", default="work/t3lite/gt_train", help="正解付きの例の置き場(コンマ区切り)")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps"
dt = torch.bfloat16 if dev == "cuda" else torch.float32
proc = AutoProcessor.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dt).to(dev)
model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules="all-linear"))
model.print_trainable_parameters()


def name_of(o):
    return re.sub(r"_\d+$", "", o).replace("akita_", "").replace("_", " ")


def question(ins):   # vlm_ground2.py と同じ
    return (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
            "Answer only JSON: {\"object\": <name>, \"pick\": [x, y], \"place\": [x, y] or null}.")


ex = []
for f in sorted(x for d in a.data.split(",") for x in glob.glob(d + "/*.npz")):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]
    if "obj" not in m["pix_rowcol"] or not m["obj_name"]:
        continue
    gr, gc = m["pix_rowcol"]["obj"]; gr = H - 1 - gr          # 生の画像の行・列
    if not (0 <= gr < H and 0 <= gc < W):
        continue
    pt = lambda r, c: [round((W - 1 - c) / W * 1000), round((H - 1 - r) / H * 1000)]   # 生の行・列 → 180° 回した画像の x, y(0〜1000)
    pl = None
    if "tgt" in m["pix_rowcol"]:
        tr, tc = m["pix_rowcol"]["tgt"]; tr = H - 1 - tr
        if 0 <= tr < H and 0 <= tc < W:
            pl = pt(tr, tc)
    ans = json.dumps({"object": name_of(m["obj_name"]), "pick": pt(gr, gc), "place": pl})
    ex.append((np.ascontiguousarray(raw[::-1, ::-1]), m["instruction"], ans))
print(f"学習の例 {len(ex)}", flush=True)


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


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
tot = a.epochs * len(ex) // a.accum; step = 0; t0 = time.time()
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, tot) / tot)))
model.train()
for ep in range(a.epochs):
    random.Random(ep).shuffle(ex); run = 0.0
    for i, (img, ins, ans) in enumerate(ex):
        loss = model(**batch_of(img, ins, ans)).loss / a.accum
        loss.backward(); run += loss.item()
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            if step % 25 == 0:
                print(f"  ep {ep + 1} step {step}/{tot} loss {run / 25:.4f} {(time.time() - t0) / step:.1f}秒/step", flush=True); run = 0.0
model.save_pretrained(a.out)
print("FT_DONE", a.out, flush=True)
