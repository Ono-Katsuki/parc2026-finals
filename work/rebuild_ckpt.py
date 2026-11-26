"""trained_params.partial.pt（学習面のパラメータ）とベースから checkpoint/ を組み直す。
chain4 でディスク枯渇により save_pretrained が失敗したときの復旧用。"""
import sys, os, json, shutil, hashlib, torch
from pathlib import Path
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "finals_pi/vendor"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
out = Path(sys.argv[1]); base = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "finals_pi/model_weights/policy"
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
pol = PI05Policy.from_pretrained(str(base))
sd = torch.load(out / "trained_params.partial.pt", map_location="cpu")
step = (out / "partial_step.txt").read_text().strip()
params = dict(pol.named_parameters()); n = 0; miss = []
with torch.no_grad():
    for k, v in sd.items():
        if k in params: params[k].copy_(v.to(params[k].dtype)); n += 1
        else: miss.append(k)
print(f"partial step={step}: 反映 {n} / 欠落 {len(miss)} {miss[:3]}")
ck = out / "checkpoint"; ck.mkdir(exist_ok=True)
pol.save_pretrained(str(ck))
for f in sorted(base.iterdir()):
    if f.is_file() and not (ck / f.name).exists(): shutil.copy2(f, ck / f.name)
p = ck / "model.safetensors"
print("checkpoint sha256", hashlib.sha256(p.read_bytes()).hexdigest()[:16], p.stat().st_size)
