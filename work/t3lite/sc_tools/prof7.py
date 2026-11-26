import time, glob, json, numpy as np, torch, sys
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
B = "Qwen/Qwen3.5-0.8B"; proc = AutoProcessor.from_pretrained(B); m = AutoModelForImageTextToText.from_pretrained(B, dtype=torch.float32).cuda()
f = sorted(glob.glob("c7_all/*.npz"))[0]; z = np.load(f, allow_pickle=True); im = Image.fromarray(np.ascontiguousarray(z["image"][::-1, ::-1])).resize((448, 448))
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "The robot must do this task: x. Where? Answer only JSON."}]}]
t = time.time(); txt = proc.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False) + '{"object": "a", "pick": [1, 2, 3], "place": [1, 2, 3]}<|im_end|>'
for _ in range(5): x = proc(text=[txt], images=[im], return_tensors="pt")
print("proc 秒/回", (time.time() - t) / 5, "トークン", x["input_ids"].shape); x = {k: v.cuda() for k, v in x.items()}; x["labels"] = x["input_ids"].clone()
for p in m.parameters(): p.requires_grad_(False)
for n, p in list(m.named_parameters())[-4:]: p.requires_grad_(True)
for k in range(3):
    torch.cuda.synchronize(); t = time.time(); l = m(**x).loss; torch.cuda.synchronize(); t1 = time.time(); l.backward(); torch.cuda.synchronize(); print("前向き", round(t1 - t, 3), "後ろ", round(time.time() - t1, 3))
print(sorted({type(mm).__name__ for mm in m.modules()})[:80]); print(torch.get_num_threads())
