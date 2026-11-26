# ★ 11/05 v4 の提出の重み: 公開 4B + HF t3lite/ft4_q4b を焼き込む(CPU・bf16)。ディスクが足りないので HF キャッシュの 4B(公開・再取得可)を RAM に写してから消す
import gc, json, shutil, os, glob, torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
OUT = "work/q4sub/pkg/model_weights/qwen"; os.makedirs(OUT, exist_ok=True)
AD = "work/t3lite/q4mac/dl/t3lite/ft4_q4b"
proc = AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B")
m = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16), AD).merge_and_unload().eval()
for p in list(m.parameters()) + list(m.buffers()):
    p.data = p.data.clone()   # mmap を切る
gc.collect(); print("merged", sum(p.numel() for p in m.parameters()) / 1e9, "B", {str(p.dtype) for p in m.parameters()}, flush=True)
shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B"))
print("free GB", shutil.disk_usage(os.path.expanduser("~")).free / 2**30, flush=True)
m.save_pretrained(OUT, max_shard_size="4GB"); proc.save_pretrained(OUT)
for f in glob.glob(OUT + "/*.json"):
    s = open(f).read()
    if "/Users/" in s or "USER" in s:
        raise SystemExit("★ パスが残る " + f)
c = json.load(open(OUT + "/config.json")); print("name_or_path", repr(c.get("_name_or_path")), flush=True)
print("MERGE_DONE", flush=True)
