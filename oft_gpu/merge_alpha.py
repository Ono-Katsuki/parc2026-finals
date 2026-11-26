#!/usr/bin/env python3
"""R1 に別レッグの変化を w 倍だけ足した重みを焼く(10/09 ユーザーの指示)。

  merged = base + w·Δ   (base = R1 を焼いたモデル model_r1base、Δ = R1 から学習したレッグの LoRA)
  頭部 = (1−w)·base の頭部 + w·レッグの頭部

LoRA のスケールは α/r に線形なので、adapter_config の lora_alpha を w 倍して焼けば w·Δ になる(soup_from_adapters と同じ原理)。
w=1 ならレッグそのもの、w=0 なら R1。r2t1sel の「狙った所の改善」と「狙っていない所の揺れ」が w でどう減るかを測るための道具。
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

COPY = ["config.json", "generation_config.json", "preprocessor_config.json",
        "processor_config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "added_tokens.json", "tokenizer.model",
        "modeling_prismatic.py", "configuration_prismatic.py", "processing_prismatic.py",
        "image_processing_prismatic.py", "dataset_statistics.json"]
HEADS = ("action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt")


def scaled_adapter(adapter_dir: Path, tmp: Path, w: float) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    for f in adapter_dir.iterdir():
        if f.name == "adapter_config.json":
            cfg = json.loads(f.read_text())
            cfg["lora_alpha"] = cfg["lora_alpha"] * w
            (tmp / f.name).write_text(json.dumps(cfg))
        elif f.is_file() and not (tmp / f.name).exists():
            (tmp / f.name).symlink_to(f.resolve())
    return tmp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="R1 を焼いたモデル(頭部も入っている dir)")
    ap.add_argument("--a", required=True, help="R1 から学習したレッグのアダプタ(ckpt dir)")
    ap.add_argument("--w", type=float, required=True, help="レッグの変化を足す割合 0〜1")
    ap.add_argument("--vendor", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not 0.0 < a.w <= 1.0:
        print("★ --w は 0 より大きく 1 以下"); return 1
    sys.path.insert(0, a.vendor)
    from transformers import AutoModelForVision2Seq
    from peft import PeftModel

    base, ad, out = Path(a.base), Path(a.a), Path(a.out)
    for pt in HEADS:
        if not (base / pt).exists() or not (ad / pt).exists():
            print(f"★ 中断: {pt} が base か adapter に無い"); return 1
    print("ベース読み込み…", flush=True)
    m = AutoModelForVision2Seq.from_pretrained(str(base), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
    probe = [n for n, _ in m.named_parameters() if "q_proj.weight" in n][:3]
    snap = {n: p.detach().clone() for n, p in m.named_parameters() if n in probe}
    tmp = Path(a.out + ".tmp_adapter")
    print(f"アダプタを w={a.w} で焼き込み: {ad}", flush=True)
    pm = PeftModel.from_pretrained(m, str(scaled_adapter(ad, tmp, a.w)), torch_dtype=torch.bfloat16)
    m = pm.merge_and_unload()
    moved = max((m.get_parameter(n).float() - snap[n].float()).abs().max().item() for n in probe)
    print(f"  代表層の最大差 {moved:.3e}", flush=True)
    if moved == 0.0:
        print("★ 中断: 焼き込み後も重みが動いていない"); return 1
    out.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(out), safe_serialization=True)
    for pt in HEADS:
        tb = torch.load(base / pt, map_location="cpu", weights_only=False)
        ta = torch.load(ad / pt, map_location="cpu", weights_only=False)
        if set(ta) != set(tb):
            print(f"★ 中断: {pt} のキー不一致"); return 1
        mix = {k: ((1 - a.w) * tb[k].float() + a.w * ta[k].float()).to(tb[k].dtype) for k in tb}
        torch.save(mix, out / pt)
        print(f"  {pt}: (1−w)·R1 + w·レッグ", flush=True)
    for f in COPY:
        s = base / f
        if s.exists():
            shutil.copy2(s, out / f)
    for need in ("modeling_prismatic.py", "configuration_prismatic.py", "dataset_statistics.json"):
        if not (out / need).exists():
            print(f"★ 中断: 必須ファイル欠落 {need}"); return 1
    cfgp = out / "config.json"
    cfg = json.loads(cfgp.read_text())
    if str(cfg.get("_name_or_path", "")).startswith("/"):
        cfg["_name_or_path"] = "openvla-oft"; cfgp.write_text(json.dumps(cfg, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"merge 完了 w={a.w} → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
