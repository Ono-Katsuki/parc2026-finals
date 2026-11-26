#!/usr/bin/env python3
"""束ごとの本数・コマ数・課題数・次元を数える(fxtrain.py / mini3.py train に渡す束の確認用)。usage: bundle_count.py D1 D2 ..."""
import re, sys, zipfile
from pathlib import Path
import numpy as np
tot = 0; names = set()
for d in sys.argv[1:]:
    n = 0; nm = set(); dim = None; fs = sorted(Path(d).glob("*.npz"))
    for p in fs:
        with zipfile.ZipFile(p) as zf:
            with zf.open("y.npy") as f:
                v = np.lib.format.read_magic(f); sh = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)[0]
            if dim is None:
                with zf.open("x.npy") as f:
                    v = np.lib.format.read_magic(f); dim = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)[0][1]
        n += sh[0]; nm.add(re.sub(r"_\d+$", "", p.stem))
    print(f"{d}: {len(fs)} 本・{n} コマ・{len(nm)} 課題・{dim} 次元", flush=True); tot += n; names |= nm
print(f"合計 {tot} コマ・{len(names)} 課題")
