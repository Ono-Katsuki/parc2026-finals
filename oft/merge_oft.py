#!/usr/bin/env python3
"""学習した LoRA をベースにマージし、提出できる形にする。

    python merge_oft.py --base ~/oft_model --adapter ~/oft_sft/ckpt_2000 --out ~/oft_merged

## なぜ検証するのか

π₀.₅ で **peft のまま保存した結果、読み込み側が state_dict を握りつぶして
視覚エンコーダが未初期化のまま動き、全タスク 0 になった**。エラーは出なかった。
同じ事故を防ぐため、マージ後に必ず

1. ベースとの重み差が **0 でない**こと（＝マージが実際に効いている）
2. remote code と統計が揃っていること（＝ trust_remote_code が解決できる）

を確認して、外れたら中断する。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

# ベースから必ず持っていくファイル。欠けると trust_remote_code が解決できない。
COPY = ("configuration_prismatic.py", "modeling_prismatic.py", "processing_prismatic.py",
        "dataset_statistics.json", "preprocessor_config.json", "processor_config.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "generation_config.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(Path.home() / "oft_model"))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--vendor", default=str(Path.home() / "oft_vendor"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.vendor)

    from transformers import AutoModelForVision2Seq
    from peft import PeftModel

    print("ベースを読み込み中…", flush=True)
    base = AutoModelForVision2Seq.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
    # マージ前のスナップショット（差分検証用）。全部は重いので代表 3 層だけ。
    probe = [n for n, _ in base.named_parameters() if "q_proj.weight" in n][:3]
    before = {n: p.detach().clone() for n, p in base.named_parameters() if n in probe}

    print("アダプタを適用してマージ…", flush=True)
    m = PeftModel.from_pretrained(base, a.adapter, torch_dtype=torch.bfloat16)
    merged = m.merge_and_unload()

    # ★ 1. 差分が 0 なら「マージしたつもり」で終わっている
    after = {n: p for n, p in merged.named_parameters() if n in probe}
    diffs = []
    for n in probe:
        if n in after:
            d = (after[n].float() - before[n].float()).abs().max().item()
            diffs.append((n, d))
    for n, d in diffs:
        print(f"  {n[:60]:<62} 最大差 {d:.3e}")
    if not diffs or max(d for _, d in diffs) == 0.0:
        print("★ 中断: マージ後もベースと完全一致。アダプタが効いていない")
        return 1

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)

    # ★ 監査 F14: save_pretrained は from_pretrained に渡したローカルパスを
    #   _name_or_path にそのまま保存する（予選でユーザー名入りパスが提出物に残った）。
    #   マージのたびに必ず潰す。
    import json as _json
    cfgp = out / "config.json"
    cfg = _json.loads(cfgp.read_text())
    if "/" == str(cfg.get("_name_or_path", ""))[:1] or "\\" in str(cfg.get("_name_or_path", "")):
        cfg["_name_or_path"] = "openvla-oft"
        cfgp.write_text(_json.dumps(cfg, indent=2))
        print("★ _name_or_path をスクラブした")

    # 頭部はアダプタ側の学習済みを使う
    for f in ("action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt"):
        s = Path(a.adapter) / f
        if not s.exists():
            print(f"★ 中断: {f} がアダプタ側に無い")
            return 1
        shutil.copy2(s, out / f)

    # ★ 2. remote code と統計
    missing = []
    for f in COPY:
        s = Path(a.base) / f
        if s.exists():
            shutil.copy2(s, out / f)
        else:
            missing.append(f)
    need = {"modeling_prismatic.py", "configuration_prismatic.py", "dataset_statistics.json"}
    if need & set(missing):
        print(f"★ 中断: 必須ファイルが欠落 {sorted(need & set(missing))}")
        return 1

    print(f"\nマージ完了 {out}")
    print("  " + " / ".join(f"{p.name}" for p in sorted(out.glob('*.pt'))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
