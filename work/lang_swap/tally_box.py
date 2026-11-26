"""box の物差し lsw / lpos の結果を数える(10/03)。lsw: 場面どおり(採点上の成功)/ 言葉どおり(指示した物が 10cm 以上動いた)/ その他。
lpos: 物についた(採点上の成功)/ 置き場所についた(入れ替えた相手が 3cm 以上動いた)/ その他。work/lang_swap/tally.py・pos_tally.py と同じ判定。
使い方: python tally_box.py <結果のディレクトリ>...(名前の _lsw / _lpos で種類を決める)"""
import json, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
imap = json.loads((R / "work/evalcfg/lang_instr_map.json").read_text())
pmap = json.loads((R / "work/evalcfg/lang_pos_map.json").read_text())


def short(k):
    return k.rsplit("_", 1)[0] if re.search(r"_\d+$", k) else k


for d in map(Path, sys.argv[1:]):
    kind = "lsw" if "lsw" in d.name else ("lpos" if "lpos" in d.name else "")
    files = sorted(d.glob("*.npz"))
    if not kind or not files:
        print(f"{d.name}: 種類が分からないかファイルが無い({len(files)})"); continue
    keys = ("場面どおり", "言葉どおり", "その他") if kind == "lsw" else ("物についた", "置き場所についた", "その他")
    tot = dict.fromkeys(keys, 0); per = []
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        if kind == "lsw":
            asked = re.match(r"pick up the (.+?) and place", imap[m["task_id"]]).group(1).replace(" ", "_")
        else:
            a, b = m.get("pos_swap") or pmap[m["task_id"]]
        res = []
        for e in m["episodes"]:
            top = e.get("disp_top3") or []
            if e["success"]:
                k = keys[0]
            elif kind == "lsw" and any(short(n).startswith(asked) and v > 0.10 for n, v in top):
                k = keys[1]
            elif kind == "lpos" and dict(top).get(b, 0) > 0.03:
                k = keys[1]
            else:
                k = keys[2]
            tot[k] += 1; res.append(k[:2])
        per.append(f"    {re.sub(r'_(table|tb)_[0-9]+$', '', m['task_id'])[:60]:60s} " + " ".join(res))
    print(f"{d.name}: {sum(tot.values())} 本  " + "  ".join(f"{k} {v}" for k, v in tot.items()))
    print("\n".join(per))
