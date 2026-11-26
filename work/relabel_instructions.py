#!/usr/bin/env python3
"""採取済み反転プールの言語指示を、公式スタイル(空間参照つき)に貼り替える。

採取時の指示は旧生成器のもので「put it back on the table」止まりだった。
公式T3は4/4が空間参照を含む("in front of the ketchup" 等)ので、
**目標がどこかを言語が指定しない**データで学習していたことになる。

元BDDL から make_reverse() を通し直すだけで新しい指示が得られる。
画像・行動・状態は一切触らないのでシミュレータは不要。

    python work/relabel_instructions.py --pool work/pool_t3_f41
"""
from __future__ import annotations
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work"))
from gen_reverse_bddl import make_reverse   # noqa: E402

BDDL_ROOT = Path.home() / "dev/LIBERO-plus/libero/libero/bddl_files"

# ★ LIBERO-plus の摂動版(_light_/_view_/_initstate_ 等)は素タスクの BDDL を共有する。
#   領域定義は同じなので、素の名前へ落として引き当てる。
import re as _re
_STRIP = _re.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                     r"|_level\d+_sample\d+|_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$"
                     r"|_noise_\d+$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.pool, "**", "*.npz"), recursive=True))
    idx = {p.stem: p for p in BDDL_ROOT.rglob("*.bddl")}
    ok = miss = same = 0
    samples = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        src = m.get("src_task", "")
        bp = idx.get(src) or idx.get(_STRIP.sub("", src))
        if bp is None:
            miss += 1
            continue
        r = make_reverse(bp.read_text())
        if r is None:
            miss += 1
            continue
        _, lang = r
        if lang == m.get("instruction"):
            same += 1
            continue
        if len(samples) < 4:
            samples.append((m.get("instruction", ""), lang))
        m["instruction"] = lang
        m["instruction_v"] = "spatial_v2"
        if not a.dry_run:
            payload = {k: d[k] for k in d.files if k != "meta"}
            payload["meta"] = json.dumps(m)
            np.savez_compressed(f, **payload)
        ok += 1
    print(f"貼り替え {ok} / 既に同じ {same} / 引けず {miss}  （全 {len(files)} ファイル）")
    for old, new in samples:
        print(f"  旧: {old}\n  新: {new}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
