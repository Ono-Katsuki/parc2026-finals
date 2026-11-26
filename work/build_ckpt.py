#!/usr/bin/env python3
"""train_sft_pi05.py が保存した学習層（trained_params.pt）をベースに載せ、
評価に使える完全なチェックポイントを書き出す。

★ save_pretrained は config.json と model.safetensors しか書かない。
  前処理器の設定（policy_preprocessor.json / 正規化統計）が無いと
  make_pre_post_processors が落ちて **評価が1分で異常終了する**。
  正規化は変えていないのでベースのものをそのまま複製する。
"""
import argparse, shutil, sys
from pathlib import Path
import torch

R = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--policy", default=str(R / "work/mps_pi05/model_weights/policy"))
ap.add_argument("--params", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

sys.path.insert(0, str(R / "work/repack/vendor"))
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "work"))
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402

print(f"ベースを読み込み: {a.policy}", flush=True)
pol = PI05Policy.from_pretrained(a.policy)
sd = torch.load(a.params, map_location="cpu")
missing = [k for k in sd if k not in dict(pol.named_parameters())]
if missing:
    print(f"★ ベースに無いキー {len(missing)} 個: {missing[:3]}")
own = dict(pol.named_parameters())
n = 0
with torch.no_grad():
    for k, v in sd.items():
        if k in own:
            own[k].copy_(v.to(own[k].dtype)); n += 1
print(f"載せ替え {n}/{len(sd)} 層", flush=True)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
pol.save_pretrained(str(out))
copied = []
for f in sorted(Path(a.policy).iterdir()):
    if f.is_file() and not (out / f.name).exists():
        shutil.copy2(f, out / f.name); copied.append(f.name)
print(f"保存 {out}  ベースから補完 {len(copied)} ファイル: {', '.join(copied[:6])}")
