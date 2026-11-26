#!/usr/bin/env python3
"""ベースと追加学習の**線形補間**を焼く(RETAIN 型、2026-09-09)。

RETAIN (Yadav, Pertsch, Levine ほか, ICLR 2026, arXiv:2512.08333) は、
追加学習後の重みを事前学習重みへ線形補間するだけで
**ID ~80% を保ったまま OOD ~30% → ~80%** を報告している(α=0.5〜0.75、FT 側寄りが良い)。

LoRA なら重みを触らずに `lora_alpha` を α 倍するだけで同じことになる
(ΔW = (alpha/r)·BA なので alpha をスケールすれば Δ がスケールする)。
行動ヘッド/proprio は α で線形補間する。

★ 我々の T3 モデルは 3 段構成:
    公開ベース → +f5rep/ckpt_27000 (= T1/T2 提出) → +t3oft/ckpt_27000 → +t3oft2/ckpt_18000
  なので「f5rep から 45k への補間」は **後ろ 2 つのアダプタを両方 α 倍**で当てる。

使い方:
  work/venv_oft/bin/python work/bake_alpha.py --base <f5rep model dir> \
      --adapters work/adapters/t3oft/ckpt_27000,work/adapters/t3oft2/ckpt_18000 \
      --alpha 0.5 --vendor finals_sub/vendor --out work/m_a05
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
import torch

COPY = ["config.json", "generation_config.json", "preprocessor_config.json",
        "processor_config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "added_tokens.json", "tokenizer.model",
        "modeling_prismatic.py", "configuration_prismatic.py", "processing_prismatic.py",
        "image_processing_prismatic.py", "dataset_statistics.json"]
HEADS = ["action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt"]


def scaled(adapter_dir: Path, tmp: Path, alpha: float) -> Path:
    """lora_alpha を alpha 倍したコピー(重みは symlink)。"""
    tmp.mkdir(parents=True, exist_ok=True)
    for f in adapter_dir.iterdir():
        if f.name == "adapter_config.json":
            cfg = json.loads(f.read_text())
            cfg["lora_alpha"] = cfg["lora_alpha"] * alpha
            (tmp / f.name).write_text(json.dumps(cfg))
        elif f.is_file():
            dst = tmp / f.name
            if not dst.exists():
                dst.symlink_to(f.resolve())
    return tmp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="補間の起点(f5rep を焼いた model dir)")
    ap.add_argument("--adapters", required=True, help="カンマ区切り。順に当てる")
    ap.add_argument("--alpha", type=float, required=True, help="0=ベース, 1=追加学習そのもの")
    ap.add_argument("--vendor", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.vendor)
    from transformers import AutoModelForVision2Seq
    from peft import PeftModel

    ads = [Path(x) for x in a.adapters.split(",") if x.strip()]
    print(f"α={a.alpha} / アダプタ {len(ads)} 枚", flush=True)
    m = AutoModelForVision2Seq.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
    probe = [n for n, _ in m.named_parameters() if "q_proj.weight" in n][:3]
    snap = {n: p.detach().clone() for n, p in m.named_parameters() if n in probe}
    tmp_root = Path(a.out + ".tmp")
    for i, ad in enumerate(ads, 1):
        sc = scaled(ad, tmp_root / f"s{i}", a.alpha)
        pm = PeftModel.from_pretrained(m, str(sc), torch_dtype=torch.bfloat16)
        m = pm.merge_and_unload()
        moved = max((m.get_parameter(n).float() - snap[n].float()).abs().max().item()
                    for n in probe)
        print(f"  アダプタ{i} {ad.parent.name}/{ad.name}: 代表層の累積最大差 {moved:.3e}", flush=True)
        if a.alpha > 0 and moved == 0.0:
            print("★ 中断: 焼き込み後も重みが動いていない"); return 1
        snap = {n: m.get_parameter(n).detach().clone() for n in probe}

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(out), safe_serialization=True)

    # 行動ヘッド / proprio は (1-α)·ベース + α·最終アダプタ
    for pt in HEADS:
        pb, pa = Path(a.base) / pt, ads[-1] / pt
        if not (pb.exists() and pa.exists()):
            print(f"★ 中断: {pt} が無い(base={pb.exists()} adapter={pa.exists()})"); return 1
        tb = torch.load(pb, map_location="cpu", weights_only=False)
        ta = torch.load(pa, map_location="cpu", weights_only=False)
        if set(ta) != set(tb):
            print(f"★ 中断: {pt} のキー不一致"); return 1
        mix = {k: ((1 - a.alpha) * tb[k].float() + a.alpha * ta[k].float()).to(tb[k].dtype)
               for k in tb}
        torch.save(mix, out / pt)
        print(f"  {pt}: (1-α)·base + α·ft", flush=True)

    for f in COPY:
        s = Path(a.base) / f
        if s.exists():
            shutil.copy2(s, out / f)
    cfgp = out / "config.json"
    if cfgp.exists():
        cfg = json.loads(cfgp.read_text()); v = str(cfg.get("_name_or_path", ""))
        if v.startswith("/") or "home" in v or "Users" in v or "workspace" in v:
            cfg["_name_or_path"] = "openvla-oft"
            cfgp.write_text(json.dumps(cfg, indent=2))
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"完了 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
