#!/usr/bin/env python3
"""動画から指定の step の絵を横に並べた 1 枚を作る(見るだけ)。usage: vsheet.py <動画> <出力 png> <step の並び(カンマ)> [拡大=2]"""
import sys, numpy as np, imageio.v2 as iio
from PIL import Image, ImageDraw
v, out, ts = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3].split(",")]; k = int(sys.argv[4]) if len(sys.argv) > 4 else 2
fr = [f for f in iio.get_reader(v)]; n = len(fr); im = []
for t in ts:
    f = Image.fromarray(fr[min(max(t, 0), n - 1)]).resize((fr[0].shape[1] * k, fr[0].shape[0] * k)); ImageDraw.Draw(f).text((4, 4), f"t{min(t, n - 1)}", fill=(255, 255, 0)); im.append(np.asarray(f))
Image.fromarray(np.concatenate(im, 1)).save(out); print(n, "frames", fr[0].shape, out)
