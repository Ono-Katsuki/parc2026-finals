"""★ 10/05 box の t2 のタスク別成否を R1(Mac 素 plain_t2 + Runpod eval_r1sub_t2)と突き合わせる。堅い(R1 8/8)・構造(0/8)・揺れる(その他)に分けて見る(feedback-one-shot-robustness)。"""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
def load(d):
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        out[f.name] = sum(bool(e.get("success")) and not e.get("collided") for e in m["episodes"])
    return out
mac, rp = load(R / "work/eval_oracle/plain_t2"), load(R / "work/evalcfg/ref_results/eval_r1sub_t2")
cls = {k: ("堅い" if mac[k] + rp.get(k, 0) == 8 else "構造" if mac[k] + rp.get(k, 0) == 0 else "揺れる") for k in mac}
print("R1: Mac", sum(mac.values()), "/ Runpod", sum(rp.values()), "| 分類", {c: sum(1 for v in cls.values() if v == c) for c in ("堅い", "揺れる", "構造")})
box = json.load(open(sys.argv[1]))
for name, d in sorted(box.items(), key=lambda x: int(x[0].split("_c")[1].split("_")[0])):
    s = {c: [0, 0] for c in ("堅い", "揺れる", "構造")}; full_w = 0; broke = []; gain = []
    for k, (ok, n) in d.items():
        c = cls.get(k)
        if c is None: continue
        s[c][0] += ok; s[c][1] += n
        if c == "揺れる" and ok == n: full_w += 1
        if c == "堅い" and ok < n: broke.append((k[:45], ok))
        if c == "揺れる": gain.append((k[:50], mac[k], rp.get(k), ok))
    print(f"\n== {name}: 合計 {sum(v[0] for v in s.values())} | 堅い {s['堅い'][0]}/{s['堅い'][1]} 揺れる {s['揺れる'][0]}/{s['揺れる'][1]} 構造 {s['構造'][0]}/{s['構造'][1]} | 揺れる 14 のうち 4/4: {full_w}")
    if broke: print("   堅いのに落とした:", broke)
for k in sorted(k for k in cls if cls[k] == "揺れる"):
    row = [box[n].get(k, [None])[0] for n in sorted(box, key=lambda x: int(x.split("_c")[1].split("_")[0]))]
    print(f"   揺れる {k[:62]:62s} R1 Mac {mac[k]} Runpod {rp.get(k)} | r2t2c {row}")
