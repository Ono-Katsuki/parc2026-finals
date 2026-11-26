#!/usr/bin/env python3
"""★ 11/02 夜 Mac のディスクが足りない(空き 11GB・スワップ 10GB)ので、rebuild_from_expert.py(土台を読み新しい 8.5GB を書く)の代わりに、
  土台の model.safetensors の expert のテンソルだけをその場で書き換える(余分なディスクは 0、メモリは expert の 1.4GB だけ)。
  条件: 土台のヘッダの expert のテンソルの dtype・shape がエクスポートと同じ(同じ学習器が書いた ckpt どうしなら同じ)。
  確かめ: 書き換えの前に土台の「expert 以外の digest」が MANIFEST と一致すること、書き換えの後に全テンソルの digest が MANIFEST の digest_all と一致すること。
  一致しなければ土台は壊れている(★ を出して終わる。80k は HF の zip から取り直せる)。
usage: python patch_expert_inplace.py <policy dir(書き換える)> <expert dir(MANIFEST.json・expert.safetensors)>
"""
import json
import shutil
import struct
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "oft_gpu"))
from export_expert import EXPERT, digest  # noqa: E402

DT = {"BF16": "torch.bfloat16", "F32": "torch.float32", "F16": "torch.float16"}


def main():
    pol, exd = Path(sys.argv[1]), Path(sys.argv[2])
    mp = pol / "model.safetensors"
    man = json.loads((exd / "MANIFEST.json").read_text())
    if tuple(man["expert_prefixes"]) != EXPERT:
        sys.exit("★ 面の名前が export のときと違う")
    with safe_open(str(mp), "pt") as f:
        keys = list(f.keys())
        nx = [k for k in keys if not k.startswith(EXPERT)]
        d_nx = digest(f, nx)
    if d_nx != man["digest_nonexpert"]:
        sys.exit(f"★ 土台の expert 以外が違う({d_nx[:12]} ≠ {man['digest_nonexpert'][:12]})→ 書き換えない")
    with open(mp, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    base_off = 8 + n
    with safe_open(str(exd / "expert.safetensors"), "pt") as g:
        ek = list(g.keys())
        if sorted(ek) != sorted(k for k in keys if k.startswith(EXPERT)):
            sys.exit("★ expert の名前の集合が土台と違う")
        # 先に全部の形を確かめてから書く(途中で止まって半端に壊さない)
        n_up = 0
        for k in ek:
            t = g.get_slice(k)
            h = hdr[k]
            if list(h["shape"]) != list(t.get_shape()):
                sys.exit(f"★ {k} の shape が違う(土台 {h['shape']} / expert {t.get_shape()})→ 書き換えない")
            if h["dtype"] != t.get_dtype():
                # ★ 11/02 20:0x 土台が F32(提出 zip の slim はモデルで F32 の引数を F32 のまま残す)・expert が BF16(途中の ckpt)なら F32 に上げる(値は変わらない)。
                #   逆(F32 → BF16)は値が丸まるので書き換えない
                # ★ 11/04 逆(土台 BF16・expert F32 = 最終 ckpt)は、提出 zip の --slim(pack_t1_pi.py: モデルで BF16 の引数だけ F32 → BF16)と同じ丸め
                #   → 提出物と同じ値になるので BF16 に直して書く(読み込み後の値も同じ)
                if not ((h["dtype"] == "F32" and t.get_dtype() == "BF16") or (h["dtype"] == "BF16" and t.get_dtype() == "F32")):
                    sys.exit(f"★ {k} の dtype が違う(土台 {h['dtype']} / expert {t.get_dtype()})→ 書き換えない")
                n_up += 1
        with open(mp, "r+b") as fh:
            for k in ek:
                b, e = hdr[k]["data_offsets"]
                t = g.get_tensor(k)
                if hdr[k]["dtype"] == "F32" and t.dtype != torch.float32:
                    t = t.to(torch.float32)
                elif hdr[k]["dtype"] == "BF16" and t.dtype != torch.bfloat16:
                    t = t.to(torch.bfloat16)
                raw = t.contiguous().view(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
                if len(raw) != e - b:
                    sys.exit(f"★ {k} の大きさが違う({len(raw)} ≠ {e - b})→ 途中で止めた(土台は壊れている)")
                fh.seek(base_off + b)
                fh.write(raw)
    for name in man["small_files"]:
        shutil.copy2(exd / name, pol / name)
    with safe_open(str(mp), "pt") as f, safe_open(str(exd / "expert.safetensors"), "pt") as g:
        if n_up == 0:
            d_all = digest(f, list(f.keys()))
            if d_all != man["digest_all"]:
                sys.exit(f"★ 書き換えた重みが元と違う({d_all[:12]} ≠ {man['digest_all'][:12]})→ 土台は壊れている")
            msg = f"全テンソルが一致(digest {d_all[:12]})"
        else:
            # 型を上げた分があるので全体の digest は MANIFEST と比べられない → expert を 1 本ずつ元の型に戻して一致、expert 以外は書き換えていない
            for k in g.keys():
                a, b = f.get_tensor(k), g.get_tensor(k)
                if not torch.equal(a, b.to(a.dtype)):
                    sys.exit(f"★ {k} が書き換え後に元と違う → 土台は壊れている")
            if digest(f, nx) != man["digest_nonexpert"]:
                sys.exit("★ expert 以外が書き換え後に変わった → 土台は壊れている")
            msg = f"expert {len(ek)} 個が値で一致(うち {n_up} 個は土台の型に合わせた: BF16↔F32、F32→BF16 は提出の --slim と同じ丸め)・expert 以外の digest も一致"
    (pol / "CURRENT").write_text(man["ckpt"] + "\n")
    print(f"{pol}: {man['ckpt']} と{msg}")


if __name__ == "__main__":
    main()
