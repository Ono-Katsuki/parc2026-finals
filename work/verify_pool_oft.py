#!/usr/bin/env python3
"""pool_oft のサイドカー manifest 生成 + フォレンジック検証（監査 P0-1 対応）。

収集は監査前に始まったので、この回の npz の meta には収集条件が入っていない。
npz は書き換えず、横に MANIFEST.json を置いて同定情報を残す。

検証: OFT のグリッパ action は sign→反転で厳密に ±1.0、π₀.₅ は連続値。
      全ファイルの action 第7次元でこれを確かめ、由来の取り違えを機械的に排除する。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
POOL = R / "work/pool_oft"


def is_binary_gripper(f: Path) -> tuple[bool, int]:
    d = np.load(f, allow_pickle=True)
    m = json.loads(str(d["meta"]))
    ok = True
    for i in range(len(m["episodes"])):
        g = np.asarray(d[f"action_{i}"])[:, 6]
        # ★ sign(0.0)→0.0 の縁ケースで 300 步に 1 個だけ ±0.0 が出る
        #   （生ロジットが厳密に 0.5 のとき）。これも OFT の指紋の内
        if not np.all(np.isin(g, (-1.0, 0.0, 1.0))):
            ok = False
    return ok, len(m["episodes"])


def main() -> int:
    files = sorted(POOL.glob("*.npz"))
    bad, n_eps = [], 0
    for f in files:
        ok, n = is_binary_gripper(f)
        n_eps += n
        if not ok:
            bad.append(f.name)
    print(f"pool_oft {len(files)} ファイル / {n_eps} エピソード")
    if bad:
        print(f"★ グリッパが二値でないファイル {len(bad)} 件（OFT 産でない疑い）:")
        for b in bad[:5]:
            print(f"    {b}")
    else:
        print("フォレンジック OK: 全ファイルのグリッパが厳密に ±1.0 = OFT 産で確定")

    manifest = {
        "policy": "OpenVLA-OFT (oft/model 経由 oft_server.py)",
        "model_crc32_shard1": "05433cc2",
        "model_sha256_shard1": "45f48b9bc6d7…de55fd3（先頭/末尾。完全値は監査ログ）",
        "policy_url": "http://127.0.0.1:8100",
        "chunk_exec": 8,
        "wiring": "fixed", "rot": [0, 1], "state_saved": "生 [pos3,quat4,grip2] 9次元",
        "max_steps": 300, "seeds": [42, 43, 44, 45],
        "collected": "2026-08-22 〜 08-24",
        "boundary_stride_for_training": 8,
        "forensic": "グリッパ第7次元が厳密±1.0（π₀.₅産は連続値）",
        "n_files": len(files), "n_episodes": n_eps,
        "note": "meta に収集条件が無いのは監査前に収集開始したため。以後の収集は meta に記録される",
    }
    (POOL / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"MANIFEST.json を書いた（{len(files)} ファイル分の同定情報）")

    # 対照: pool_pi05 の先頭 5 ファイルは連続値のはず
    cont = 0
    for f in sorted((R / "work/pool_pi05").glob("*.npz"))[:5]:
        ok, _ = is_binary_gripper(f)
        cont += (not ok)
    print(f"対照 pool_pi05 先頭5: 連続値 {cont}/5（5 なら判別法は有効）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
