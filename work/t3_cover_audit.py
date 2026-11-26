#!/usr/bin/env python3
"""11/02 T3 の格子の網羅の棚卸し(records/2026-10-30/r3x.md「網羅の点検」、ユーザーの指示)。

格子の課題(work/t3_grid/MANIFEST.tsv)ごとに、
  init: 初期状態の置き場(*.pruned_init)ごとの本数(最大)
  試行: 先生の summary_*.json(プールごと)にある試行数・成功数・失敗の理由
  手本: プールにある npz の本数(成功だけが npz になる)
を集める。Mac と box で別々に回して JSON を出し、merge で突き合わせる。
usage: python t3_cover_audit.py scan <出力 json> <プールの glob> [--init <init の glob>]...
       python t3_cover_audit.py merge <MANIFEST.tsv> <配合の R3T3M_MIX.json> <出力 tsv> <scan の json> ...
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict


def scan(out, pool_globs, init_globs):
    import torch
    att = defaultdict(lambda: {"tries": 0, "ok": 0, "why": Counter(), "pools": Counter(), "npz": 0, "steps_ok": []})
    pools = sorted({d for g in pool_globs for d in glob.glob(g) if os.path.isdir(d)})
    for d in pools:
        pn = os.path.basename(d.rstrip("/"))
        for sf in glob.glob(d + "/summary_*.json"):
            try:
                rows = json.load(open(sf))
            except Exception as e:
                print("★ 読めない", sf, type(e).__name__); continue
            for r in rows if isinstance(rows, list) else []:
                a = att[r.get("task", "?")]
                a["tries"] += 1; a["pools"][pn] += 1
                if r.get("ok"):
                    a["ok"] += 1; a["steps_ok"].append(int(r.get("steps") or 0))
                else:
                    a["why"][str(r.get("why"))] += 1
        for f in glob.glob(d + "/*.npz"):
            stem = os.path.basename(f).rsplit("__i", 1)[0]
            att[stem]["npz"] += 1
    inits = defaultdict(dict)
    for g in init_globs:
        for d in glob.glob(g):
            for f in glob.glob(d + "/*.pruned_init"):
                stem = os.path.basename(f)[:-len(".pruned_init")]
                try:
                    n = len(torch.load(f, weights_only=False))
                except Exception:
                    n = -1
                inits[stem][os.path.basename(d)] = n
    json.dump({"pools": [os.path.basename(p) for p in pools], "att": {k: {**v, "why": dict(v["why"]), "pools": dict(v["pools"])} for k, v in att.items()},
               "inits": inits}, open(out, "w"), ensure_ascii=False)
    print(f"プール {len(pools)}・試行のある課題 {sum(1 for v in att.values() if v['tries'])}・init のある課題 {len(inits)} → {out}")


def place(x):
    if ("cabinet" in x or "drawer" in x) and "top_side" not in x:
        return "引き出しの中"
    if "top_side" in x:
        return "天面"
    for k, nm in (("microwave", "電子レンジ"), ("shelf", "棚"), ("rack", "ラック"), ("basket", "籠"), ("tray", "トレイ"), ("stove", "コンロ"), ("plate", "皿"),
                  ("bowl", "丼"), ("desk", "机"), ("table", "机"), ("home", "机")):
        if k in x:
            return nm + ("の上" if "top" in x and k == "microwave" else "")
    return x.split("_")[0]


def merge(man_tsv, mix_json, out_tsv, scans):
    import csv
    man = {r["file"][:-5]: r for r in csv.DictReader(open(man_tsv), delimiter="\t")}
    mix = json.load(open(mix_json))["cells"]
    att = defaultdict(lambda: {"tries": 0, "ok": 0, "why": Counter(), "pools": Counter(), "npz": 0})
    inits = defaultdict(dict)
    for s in scans:
        d = json.load(open(s))
        for k, v in d["att"].items():
            a = att[k]; a["tries"] += v["tries"]; a["ok"] += v["ok"]; a["npz"] += v["npz"]
            a["why"].update(v["why"]); a["pools"].update(v["pools"])
        for k, v in d["inits"].items():
            inits[k].update(v)
    rows = []
    for stem, r in sorted(man.items()):
        a = att.get(stem, {"tries": 0, "ok": 0, "why": Counter(), "pools": Counter(), "npz": 0})
        ni = max(inits.get(stem, {}).values(), default=0)
        inmix = mix.get(stem, 0)
        if inmix:
            st = "手本あり"
        elif a["npz"] or a["ok"]:
            st = "成功はあるが配合に無い"
        elif ni <= 0:
            st = "init なし"
        elif not a["tries"]:
            st = "未試行"
        else:
            st = "試して失敗"
        top = Counter(a["why"]).most_common(3)
        rows.append({"task": stem, "type": r["cell_type"], "scene": r["scene"], "X": r["X"], "from": place(r["from"]), "to": place(r["to"]),
                     "status": st, "mix": inmix, "npz": a["npz"], "init": ni, "tries": a["tries"], "ok": a["ok"],
                     "why": "; ".join(f"{w} {n}" for w, n in top), "notes": r["notes"][:60]})
    with open(out_tsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(rows)
    c = Counter(r["status"] for r in rows)
    print("格子の課題", len(rows), dict(c))
    un = [r for r in rows if r["status"] != "手本あり"]
    print("\n手本なし: 元 → 先 × 状態")
    for (f, t, s), n in Counter((r["from"], r["to"], r["status"]) for r in un).most_common():
        print(f"  {n:4d} {f} → {t}  [{s}]")
    print("\n試して失敗の理由(課題ごとの最多を数える)")
    print(" ", Counter(r["why"].split(" ")[0] for r in un if r["status"] == "試して失敗").most_common(12))


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        out = sys.argv[2]; rest = sys.argv[3:]
        pg = [a for i, a in enumerate(rest) if not a.startswith("--") and (i == 0 or rest[i - 1] != "--init")]
        ig = [rest[i + 1] for i, a in enumerate(rest) if a == "--init"]
        scan(out, pg, ig)
    else:
        merge(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
