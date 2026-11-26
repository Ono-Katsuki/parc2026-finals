#!/usr/bin/env python3
"""peft でラップしたまま保存されたチェックポイントを、素の π₀.₅ が読める形に直す。

    venv/bin/python work/merge_lora_ckpt.py work/aug_sft/ckpt_2000 [出力先]

## なぜ要るのか

`get_peft_model(vision_tower, cfg)` でラップした状態で `save_pretrained` すると、
視覚エンコーダのキーが

    ...vision_tower.base_model.model.vision_model.encoder.layers.0.self_attn.q_proj.base_layer.weight
                    ^^^^^^^^^^^^^^^^                                              ^^^^^^^^^^^

のように **`base_model.model.` と `base_layer.` が挿入される**。
素の `PI05Policy.from_pretrained` はこれを解決できず、
**「Could not load state dict」を警告で握り潰して視覚エンコーダを未初期化のまま動かす。**
文字どおり目が見えない状態になり、評価が 0/9 になった（学習は壊していなかった）。

## やること

1. `base_model.model.` と `base_layer.` を取り除いてキーを素の形に戻す
2. **LoRA を本体に畳み込む**: `W' = W + (alpha/r) · B @ A`
3. `lora_*` のテンソルは落とす（畳み込み済みなので不要）

学習時の設定は `LoraConfig(r=R, lora_alpha=R*2)` なので **scaling = 2.0**。
`--scaling` で上書きできる。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("src", help="peft ラップ状態のチェックポイント")
    p.add_argument("dst", nargs="?", help="出力先（既定: <src>_merged）")
    p.add_argument("--scaling", type=float, default=2.0,
                   help="lora_alpha / r。学習は alpha=2r なので 2.0")
    a = p.parse_args()
    src = Path(a.src)
    dst = Path(a.dst) if a.dst else src.parent / (src.name + "_merged")

    sd = load_file(str(src / "model.safetensors"))
    print(f"読み込み {len(sd)} テンソル")

    # LoRA の A/B を対応づける
    lora: dict[str, dict[str, torch.Tensor]] = {}
    for k in list(sd):
        m = re.match(r"(.*)\.lora_([AB])\.default\.weight$", k)
        if m:
            lora.setdefault(m.group(1), {})[m.group(2)] = sd.pop(k)
    print(f"  LoRA 対 {len(lora)} 組（scaling={a.scaling}）")

    merged = 0
    for stem, ab in lora.items():
        if "A" not in ab or "B" not in ab:
            print(f"  ★ {stem}: A か B が欠けている。飛ばす", file=sys.stderr)
            continue
        wk = f"{stem}.base_layer.weight"
        if wk not in sd:
            print(f"  ★ {wk} が無い。飛ばす", file=sys.stderr)
            continue
        w = sd[wk].float()
        delta = (ab["B"].float() @ ab["A"].float()) * a.scaling
        if delta.shape != w.shape:
            print(f"  ★ 形が合わない {delta.shape} vs {w.shape}。飛ばす", file=sys.stderr)
            continue
        sd[wk] = (w + delta).to(sd[wk].dtype)
        merged += 1
    print(f"  本体に畳み込んだ: {merged} 層")

    # キーを素の形に戻す
    out, renamed = {}, 0
    for k, v in sd.items():
        nk = k.replace("base_model.model.", "").replace(".base_layer.", ".")
        if nk != k:
            renamed += 1
        if nk in out:
            print(f"  ★ キー衝突: {nk}", file=sys.stderr)
        out[nk] = v
    print(f"  改名 {renamed} キー → 最終 {len(out)} テンソル")

    dst.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})
    # config と**正規化統計**も持っていく（欠けると評価時に既定値へ落ちて静かに壊れる）
    for f in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json",
              "policy_preprocessor_step_2_normalizer_processor.safetensors",
              "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
        s = src / f
        if s.exists():
            (dst / f).write_bytes(s.read_bytes())
    print(f"\n保存: {dst}")
    print("★ 読み込めるか必ず確認すること（Could not load state dict は警告で握り潰される）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
