"""★ 11/12 Qwen3.5-0.8B に LoRA を焼き込んで提出サーバの model_weights/<名前> の形(fp16 の safetensors + processor)で書く。config の _name_or_path は潰す(ビルドパスを残さない)。
   usage: python bake_q.py <LoRA の dir> <出力 dir>"""
import sys, json, torch
from pathlib import Path
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
ad, out = sys.argv[1], Path(sys.argv[2]); B = "Qwen/Qwen3.5-0.8B"
m = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(B, dtype=torch.float32), ad).merge_and_unload().half()
for f in out.glob("*"): f.unlink()
out.mkdir(parents=True, exist_ok=True); m.save_pretrained(out); AutoProcessor.from_pretrained(B).save_pretrained(out)
c = json.load(open(out / "config.json")); c.pop("_name_or_path", None); json.dump(c, open(out / "config.json", "w"), indent=2)
bad = [f.name for f in out.glob("*.json") if "USER" in f.read_text(errors="ignore") or "/Users/" in f.read_text(errors="ignore")]
print("BAKE_DONE", out, sorted(f.name for f in out.glob("*")), "パス残り", bad, flush=True)
