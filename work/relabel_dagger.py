#!/usr/bin/env python3
"""F18: OFT が訪問した状態に教師 π₀.₅ でラベルを貼り直す（DAgger 型蒸留）。

    python work/relabel_dagger.py [出力=work/pool_dagger] [--limit N]

## なぜやるか
F16（OFT を教師にして π₀.₅ を学習）は −7.6pt で失敗した。教える向きが逆だった。
こちらは向きが実績側（π₀.₅ → OFT、予選で +20pt）で、かつ状態分布が**生徒が実際に
踏むもの**になる。純 BC 蒸留の複合誤差（序盤のズレで教師が見たことのない状態へ発散）
を直接潰す形。

## 何を作るか
pool_oft の各エピソードから **chunk 境界（t=0,8,16,…）だけ**を取り、その観測に対する
π₀.₅ の行動チャンクを記録する。OFT 学習側は `--data` にこれを食わせ、
**boundary-stride は 8**（元の訪問系列の刻み）で読む。

## 重要な注意
- 画像は npz に**生**（回転前）で入っている。推論には collect_dpo と同じ 180 度回転を掛ける
- state は生 [pos3, quat4, grip2]。π₀.₅ には **axisangle** で渡す（本番サーバと同じ規約）
- **失敗エピソードの状態も使う**。教師ラベルなので、生徒が失敗した状態こそ価値がある
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work"))

CHUNK = 8   # OFT の実行チャンク＝訪問系列の刻み


def quat2axisangle(q):
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3, np.float32)
    return (np.asarray(q[:3], np.float32) * 2.0 * math.acos(w) / den).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(R / "work/pool_dagger"))
    ap.add_argument("--src", default=str(R / "work/pool_oft"))
    ap.add_argument("--limit", type=int, default=0, help="先頭 N ファイルだけ（試走用）")
    a = ap.parse_args()

    os.environ.setdefault("PARC_CACHE", str(R / "work/mps_pi05/model_weights/hf_cache"))
    # ★ collect_dpo は import 時に PARC_POLICY を読む（既定 /tmp/mpsw/... で存在しない）
    os.environ.setdefault("PARC_POLICY", str(R / "work/mps_pi05/model_weights/policy"))
    # ★ collect_dpo は import 時に sys.argv[1] を N_EP として読む（モジュール直下）。
    #   こちらの引数を食わせないよう、import の間だけ argv を隠す
    _argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        import collect_dpo as cd
    finally:
        sys.argv = _argv
    from dpo_data_loader import _decode_one
    pol, pre, post, dev, torch = cd.load_policy()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.src).glob("*.npz"))
    if a.limit:
        files = files[:a.limit]
    t0 = time.time(); n_st = 0

    for fi, f in enumerate(files, 1):
        dst = out / f.name
        if dst.exists():
            continue
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        packs = {}
        kept = []
        for i, e in enumerate(meta["episodes"]):
            st = np.asarray(d[f"state_{i}"])
            T = len(st)
            idxs = list(range(0, T, CHUNK))
            acts = []
            for si in idxs:
                fr = _decode_one(d[f"front_{i}"], si)
                wr = _decode_one(d[f"wrist_{i}"], si)
                # ★ collect_dpo と同じ 180 度回転（npz は生画像）
                # ★ 画像は CHW float32 [0,1] で渡す（train_sft_pi05.make_batch と同形式）。
                #   collect_dpo は環境から CHW で受け取るので HWC のまま渡すと
                #   224 チャンネルの conv になって落ちる
                fr = np.transpose(fr[::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0
                wr = np.transpose(wr[::-1, ::-1], (2, 0, 1)).astype(np.float32) / 255.0
                b = {"observation.images.image": fr,
                     "observation.images.image2": wr,
                     "observation.state": np.concatenate([
                         st[si][:3], quat2axisangle(st[si][3:7]),
                         st[si][7:9]]).astype(np.float32),
                     "task": meta["instruction"]}
                bt = {k: (torch.as_tensor(np.ascontiguousarray(v))[None]
                          if isinstance(v, np.ndarray) else v) for k, v in b.items()}
                with torch.no_grad():
                    bb = pre(bt)
                    bb = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                          for k, v in bb.items()}
                    o = pol.predict_action_chunk(bb)
                    o = post(o)
                if isinstance(o, dict):
                    o = o.get("action", next(iter(o.values())))
                ch = o.detach().float().cpu().numpy()
                if ch.ndim == 3:
                    ch = ch[0]
                acts.append(ch[:CHUNK].astype(np.float32))   # 実行される 8 本だけ残す
                n_st += 1
            packs[f"tstate_{len(kept)}"] = st[idxs].astype(np.float32)
            packs[f"taction_{len(kept)}"] = np.stack(acts)     # (n_boundary, 8, 7)
            packs[f"tidx_{len(kept)}"] = np.asarray(idxs, np.int32)
            packs[f"front_{len(kept)}"] = d[f"front_{i}"]
            packs[f"wrist_{len(kept)}"] = d[f"wrist_{i}"]
            kept.append({"src_ep": i, "seed": e["seed"], "oft_success": e["success"],
                         "steps": int(T), "n_boundary": len(idxs)})
        np.savez_compressed(
            dst,
            meta=json.dumps({"task_id": meta["task_id"], "category": meta["category"],
                             "instruction": meta["instruction"],
                             "kind": "dagger_relabel",
                             "teacher": "pi05 (work/mps_pi05)", "visited_by": "OpenVLA-OFT",
                             "chunk": CHUNK, "state_rot": "axisangle",
                             "boundary_stride": CHUNK,
                             "episodes": kept}),
            **packs)
        el = time.time() - t0
        print(f"[{fi}/{len(files)}] {f.name[:44]} 状態 {n_st:,} "
              f"{el/fi:.1f}秒/ファイル 残り {(len(files)-fi)*el/fi/3600:.1f}h", flush=True)
    print(f"完了 {len(files)} ファイル / 状態 {n_st:,} / {(time.time()-t0)/3600:.2f}h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
