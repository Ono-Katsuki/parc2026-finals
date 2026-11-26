#!/usr/bin/env python3
"""2つの LoRA アダプタから直接 soup(重み平均)を作る。ディスク節約版。

原理: merged_i = base + Δ_i (Δ_i = B_i A_i · α/r) なので
      soup = (merged_1 + merged_2)/2 = base + Δ_1/2 + Δ_2/2。
LoRA のスケールは α/r に線形なので、**α を半分にして順に焼き込めば**
per-seed のマージ済みモデル(15GB×2)を作らずに同じ soup が得られる。
(丸め順序は soup_avg.py と異なるが、評価するビット=提出するビットの原則でこの出力を正とする)

頭部(action_head/proprio_projector)は2つの state_dict の単純平均。
検証: 各適用ステップで代表層の重みが動くこと(差分ゼロ=効いていない、を検出)。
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


def halve_alpha(adapter_dir: Path, tmp: Path):
    """adapter を α/2 にした一時コピーを作る(config だけ書き換え、重みは symlink)。"""
    tmp.mkdir(parents=True, exist_ok=True)
    for f in adapter_dir.iterdir():
        if f.name == "adapter_config.json":
            cfg = json.loads(f.read_text())
            cfg["lora_alpha"] = cfg["lora_alpha"] / 2.0
            (tmp / f.name).write_text(json.dumps(cfg))
        elif f.is_file():
            dst = tmp / f.name
            if not dst.exists():
                dst.symlink_to(f.resolve())
    return tmp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--a", required=True, help="アダプタ1(ckpt dir)")
    ap.add_argument("--b", required=True, help="アダプタ2(ckpt dir)")
    ap.add_argument("--vendor", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.vendor)
    from transformers import AutoModelForVision2Seq
    from peft import PeftModel

    print("ベース読み込み…", flush=True)
    m = AutoModelForVision2Seq.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
    if torch.cuda.is_available():
        m = m.to("cuda"); print("GPU に載せて焼く", flush=True)
    probe = [n for n, _ in m.named_parameters() if "q_proj.weight" in n][:3]
    snap = {n: p.detach().clone() for n, p in m.named_parameters() if n in probe}

    tmp_root = Path(a.out + ".tmp_adapters")
    for i, ad in enumerate([a.a, a.b], 1):
        half = halve_alpha(Path(ad), tmp_root / f"half{i}")
        print(f"アダプタ{i} を α/2 で焼き込み: {ad}", flush=True)
        pm = PeftModel.from_pretrained(m, str(half), torch_dtype=torch.bfloat16)
        m = pm.merge_and_unload()
        moved = max((m.get_parameter(n).float() - snap[n].float()).abs().max().item()
                    for n in probe)
        print(f"  代表層の累積最大差 {moved:.3e}", flush=True)
        if moved == 0.0:
            print("★ 中断: 焼き込み後も重みが動いていない")
            return 1
        snap = {n: m.get_parameter(n).detach().clone() for n in probe}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(out), safe_serialization=True)

    # 頭部は2ランの平均
    for pt in ("action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt"):
        ta = torch.load(Path(a.a) / pt, map_location="cpu", weights_only=False)
        tb = torch.load(Path(a.b) / pt, map_location="cpu", weights_only=False)
        if set(ta) != set(tb):
            print(f"★ 中断: {pt} のキー不一致")
            return 1
        avg = {k: ((ta[k].float() + tb[k].float()) / 2).to(ta[k].dtype) for k in ta}
        torch.save(avg, out / pt)
        print(f"  {pt}: 平均", flush=True)

    missing = []
    for f in COPY:
        s = Path(a.base) / f
        if s.exists():
            shutil.copy2(s, out / f)
        else:
            missing.append(f)
    need = {"modeling_prismatic.py", "configuration_prismatic.py", "dataset_statistics.json"}
    if need & set(missing):
        print(f"★ 中断: 必須ファイル欠落 {sorted(need & set(missing))}")
        return 1

    cfgp = out / "config.json"
    cfg = json.loads(cfgp.read_text())
    v = str(cfg.get("_name_or_path", ""))
    if v.startswith("/") or "\\" in v:
        cfg["_name_or_path"] = "openvla-oft"
        cfgp.write_text(json.dumps(cfg, indent=2))
        print("  _name_or_path をスクラブ")
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"soup 完了 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
