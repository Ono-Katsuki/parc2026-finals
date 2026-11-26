"""★ 11/06 v5: 画面の点 + 高さ(世界の座標を直接は 18cm ずれた。点 + 高さならカメラ行列で戻せる)。以下は v3 の説明。
★ 11/04 v3: 掴む位置と置く位置の 3 次元の座標(mm、道具の手へ渡す)。v2 = 画面上の 2 点(ユーザーの指示)。v1 = 最初に掴む物の枠だけ。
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
ap.add_argument("--resume", default="", help="★ 11/12 既存の LoRA から続ける(公式 init の例を足す短い追い学習用)")
ap.add_argument("--replay", default="", help="忘れ止めに混ぜる例の置き場(コンマ区切り)"); ap.add_argument("--replay-n", type=int, default=0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps"
dt = torch.bfloat16 if dev == "cuda" else torch.float32
proc = AutoProcessor.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dt).to(dev)
if a.resume:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.resume, is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules="all-linear"))
model.print_trainable_parameters()


def name_of(o):
    return re.sub(r"_\d+$", "", o).replace("akita_", "").replace("_", " ")


def question(ins):   # vlm_ground2.py と同じ
    return (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
            "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")


ex = []
FS = sorted(x for d in a.data.split(",") for x in glob.glob(d + "/*.npz"))
if a.replay:
    RP = sorted(x for d in a.replay.split(",") for x in glob.glob(d + "/*.npz")); random.Random(0).shuffle(RP); FS += RP[:a.replay_n]
for f in FS:
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); raw = z["image"]; H, W = raw.shape[:2]
    if "obj" not in m["pix_rowcol"] or not m["obj_name"]:
        continue
    gr, gc = m["pix_rowcol"]["obj"]; gr = H - 1 - gr          # 生の画像の行・列
    if not (0 <= gr < H and 0 <= gc < W):
        continue
    W_ = m["world"]; P_ = m["pix_rowcol"]; rc = lambda k: [round((W - 1 - P_[k][1]) / W * 1000), round(P_[k][0] / H * 1000), round(float(W_[k][2]) * 1000)]   # 180° 回した画面の列・行、高さ
    ans = json.dumps({"object": name_of(m["obj_name"]), "pick": rc("obj"), "place": rc("tgt") if "tgt" in W_ and "tgt" in P_ else None})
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
            if dev == "mps": torch.mps.empty_cache()   # ★ 11/07 3,543 例で step 50〜75 に他の割り当て 13GB で落ちた
            if step % 200 == 0: model.save_pretrained(a.out + "_mid")
            if step % 25 == 0:
                print(f"  ep {ep + 1} step {step}/{tot} loss {run / 25:.4f} {(time.time() - t0) / step:.1f}秒/step", flush=True); run = 0.0
model.save_pretrained(a.out)
print("FT_DONE", a.out, flush=True)
