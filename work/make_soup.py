"""trained_params.partial.pt を単純平均して sft_t3_<out>/ に置く。 python work/make_soup.py <out> <tag1> <tag2> [...]"""
import sys, torch
from pathlib import Path
out, tags = sys.argv[1], sys.argv[2:]
sds = [torch.load(f"work/sft_t3_{t}/trained_params.partial.pt", map_location="cpu") for t in tags]
keys = list(sds[0].keys()); assert all(list(s.keys()) == keys for s in sds)
avg = {k: torch.stack([s[k].float() for s in sds]).mean(0).to(sds[0][k].dtype) for k in keys}
for i, t in enumerate(tags):
    num = sum(((sds[i][k].float() - avg[k].float()) ** 2).sum() for k in keys) ** 0.5
    den = sum((avg[k].float() ** 2).sum() for k in keys) ** 0.5
    print(f"  {t} ↔ 平均 相対距離 {100 * num / den:.2f}%")
d = Path(f"work/sft_t3_{out}"); d.mkdir(exist_ok=True)
torch.save(avg, d / "trained_params.partial.pt")
(d / "partial_step.txt").write_text("soup:" + "+".join(tags) + "\n")
print("saved", d / "trained_params.partial.pt", len(keys), "tensors")
