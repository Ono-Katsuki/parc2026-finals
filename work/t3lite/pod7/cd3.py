# 通しの最初の画で、物・置き先が画面の端(= 画面の外)に居る本数を数え、何枚かを並べた絵にする(測定専用)
import sys, json, glob, numpy as np
from PIL import Image
out = sys.argv[1]; n = 0; edge = []; tiles = []
for d in sys.argv[2:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); n += 1; p = m["pix_rowcol"]; o = p["obj"]; t = p.get("tgt")
        eo = min(o) <= 0 or max(o) >= 127; et = t is not None and (min(t) <= 0 or max(t) >= 127)
        if eo or et: edge.append((m["task"][:70], m["ep"], "物" if eo else "", "置き先" if et else "", o, t)); 
        if eo and len(tiles) < 12: tiles.append(np.concatenate([z["image"][::-1, ::-1], z["wrist"]], 1))
print("全", n, "本・物が端", sum(1 for e in edge if e[2]), "・置き先が端", sum(1 for e in edge if e[3]), "・どちらか", len(edge))
for e in edge: print(" ", *e)
if tiles:
    rows = [np.concatenate(tiles[i:i + 3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[i:i + 3])), 1) for i in range(0, len(tiles), 3)]; Image.fromarray(np.concatenate(rows, 0)).resize((256 * 3 * 2, 128 * len(rows) * 2), Image.NEAREST).save(out)
