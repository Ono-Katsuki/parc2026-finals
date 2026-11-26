#!/usr/bin/env python3
"""★ 11/21 π の方策 2 つの重みを補間する(同じ親から続けた近い重みどうし。例: 候補 r3t1ms4 14k と、そこから作り直した手本で続けた r3t1rt 14k)。
   out = (1 − α)·A + α·B。違うテンソルだけ補間し、同じテンソルは A のまま(非 expert はビット一致で残る)。dtype は A に合わせる。ほかのファイルは A から写す。
   B を A の dtype に落として同じなら「同じ」と数える(保存の精度だけの違いを補間しない)。
   usage: pi_lerp.py <policy A> <policy B> <out> [α=0.5]   印 PI_LERP_DONE"""
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    A, B, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); al = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    assert 0.0 < al < 1.0, "α は 0 と 1 の間"
    assert not O.exists(), "出力先が既にある"
    out = {}; nd = ns = 0; dmax = 0.0; names = set()
    with safe_open(str(A / "model.safetensors"), "pt") as fa, safe_open(str(B / "model.safetensors"), "pt") as fb:
        ka, kb = set(fa.keys()), set(fb.keys()); assert ka == kb, f"キーが違う: A だけ {len(ka - kb)}・B だけ {len(kb - ka)}"
        meta = fa.metadata()
        for k in sorted(ka):
            a, b = fa.get_tensor(k), fb.get_tensor(k); assert a.shape == b.shape, k
            if not a.is_floating_point(): out[k] = a; ns += 1; continue
            af, bf = a.float(), b.float()
            if torch.equal(af, bf.to(a.dtype).float()): out[k] = a; ns += 1; continue
            out[k] = ((1 - al) * af + al * bf).to(a.dtype); nd += 1; dmax = max(dmax, float((af - bf).abs().max())); names.add(k.split(".")[0] + "." + (k.split(".")[1] if "." in k else ""))
    assert nd > 0, "A と B が同じ"
    O.mkdir(parents=True)
    for f in A.iterdir():
        if f.name != "model.safetensors": (shutil.copytree if f.is_dir() else shutil.copy2)(f, O / f.name)
    save_file(out, str(O / "model.safetensors"), metadata=meta)
    print(f"補間 {nd} テンソル・A のまま {ns} テンソル・|A − B| の最大 {dmax:.4g}・α {al}")
    print("補間した枝: " + " ".join(sorted(names))[:400])
    print("PI_LERP_DONE")


if __name__ == "__main__":
    main()
