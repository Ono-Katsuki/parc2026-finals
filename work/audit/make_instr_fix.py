#!/usr/bin/env python3
"""10/20 指示文の誤りの差し替え表(切れた指示文 → 直した指示文)を作る。
gen_t3_bench の _TAIL が対象の句も切っていて "the yellow and white mug" → "the yellow" になっていた(5836c82 で修正)。
R2 の T3 プールの npz には古い指示文が入ったまま(言い換えの写し pool_t3lang・r2t3ft の pool_t3s3 も同じ)。データは書き換えず、学習の読み込みで
PARC_INSTR_FIX=<この表> を指定したときだけ差し替える(work/dpo_data_loader.py の load_episodes)。
言い換えを保つため task_id 単位の置き換えではなく、対象の句だけを "the yellow and white mug" に戻す。
直した指示文が今の BENCH.json(t3_train)と一致するかを、言い換えでない手本で確かめる。"""
import glob, io, json, re, sys, zipfile
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
BAD = re.compile(r"\bthe yellow\b(?! and white)")


def meta_of(f):
    with zipfile.ZipFile(f) as z:
        return json.loads(str(np.load(io.BytesIO(z.read("meta.npy")), allow_pickle=True)))


def main():
    pools = sys.argv[1:] or ["t3s", "t3s2", "t3s3", "t3v", "t3v2", "t3x2", "t3b", "t3b2", "t3lang", "t3x", "t3xj"]
    bench = json.loads((R / "work/t3_train/BENCH.json").read_text())
    fix = {}; n = {}; ok_bench = 0
    for p in pools:
        n[p] = 0
        for f in sorted(glob.glob(str(R / "work" / f"pool_{p}" / "*.npz"))):
            m = meta_of(f); ins = m.get("instruction", "")
            if not BAD.search(ins):
                continue
            new = BAD.sub("the yellow and white mug", ins); n[p] += 1
            assert fix.get(ins, new) == new
            fix[ins] = new
            want = (bench.get(m["task_id"]) or {}).get("language")
            if p != "t3lang":
                assert want == new, (f, ins, new, want)
                ok_bench += 1
    out = R / "work/evalcfg/r3_instr_fix.json"
    out.write_text(json.dumps(dict(sorted(fix.items())), ensure_ascii=False, indent=1) + "\n")
    print(f"切れた指示文 {sum(n.values())} 本 {n}・異なり {len(fix)} → {out}(言い換えでない {ok_bench} 本は今の BENCH.json と一致)")


if __name__ == "__main__":
    main()
