#!/usr/bin/env python3
"""反転採取プール(reverse_harvest 出力) → dpo_data スキーマへ変換する。

差分は 3 点だけで、行動・状態・画像の中身は無変換:
  1. episodes メタに success/collided/seed が無い
     → 採取ゲート(第1相done ∧ 戻り<5cm ∧ 非対象物変位≤1mm=公式衝突定義)を
       通った本だけが保存されているので success=True / collided=False は構成上正しい。
  2. front/wrist が object 配列(JPEG bytes のリスト)
     → dpo 形式の「4バイト長 + JPEG」連結バッファ(uint8)へ詰め替える
       (convert_data.split_jpegs / dpo_data_loader が読むのはこちら)。
  3. category は "Track3 Reversal" のまま(select_episodes のブースト対象外)。

使い方: rev_to_dpo.py --src <pool_t3_rev(s*可)> --out <data_t3>
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np


def pack_jpegs(objs) -> np.ndarray:
    buf = b"".join(struct.pack("<I", len(bytes(j))) + bytes(j) for j in objs)
    return np.frombuffer(buf, dtype=np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="rev プール(シャード親ディレクトリ可)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", default="", help="除外する task_id(=bddl stem) の一覧ファイル。"
                    "評価holdoutと同名の反転デモを学習から外す(リーク防止)")
    a = ap.parse_args()
    excl = set()
    if a.exclude and Path(a.exclude).exists():
        excl = {l.strip() for l in Path(a.exclude).read_text().splitlines() if l.strip()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.src).rglob("*.npz"))
    n_f = n_ep = n_ex = 0
    for f in files:
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        if m["task_id"] in excl:
            n_ex += 1
            continue
        eps = []
        payload = {}
        for e in m["episodes"]:
            i = e["ep"]
            if f"action_{i}" not in d.files:
                continue
            fr = d[f"front_{i}"]
            wr = d[f"wrist_{i}"]
            # object 配列なら詰め替え、既に uint8 バッファならそのまま
            payload[f"front_{i}"] = pack_jpegs(fr) if fr.dtype == object else fr
            payload[f"wrist_{i}"] = pack_jpegs(wr) if wr.dtype == object else wr
            payload[f"state_{i}"] = np.asarray(d[f"state_{i}"], np.float32)
            payload[f"action_{i}"] = np.asarray(d[f"action_{i}"], np.float32)
            eps.append({"seed": int(e.get("src_ep", i)), "success": True,
                        "collided": False, "steps": int(e["steps"]),
                        "back": e.get("back")})
            n_ep += 1
        if not eps:
            continue
        payload["meta"] = json.dumps({
            "task_id": m["task_id"], "category": m.get("category", "Track3 Reversal"),
            "instruction": m["instruction"], "round": 0, "seed0": 0,
            "src_task": m.get("src_task"), "harvest": m.get("harvest"),
            "episodes": eps})
        # シャード横断の同名衝突を避ける(親ディレクトリ名を前置)
        np.savez_compressed(out / f"{f.parent.name}__{f.name}", **payload)
        n_f += 1
    print(f"rev_to_dpo: {n_f} ファイル / {n_ep} エピソード → {out} (holdout除外 {n_ex})")
    if n_ep == 0:
        print("★ 0 エピソード。--src を確認", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
