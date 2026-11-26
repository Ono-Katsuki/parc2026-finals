#!/usr/bin/env python3
"""T3 用 OFT 学習データの選定(2026-09-08)。速いデモ(rh_official --mag-scale)のプールから
   タスク別・公式 init 別に「速い順」で採り、dpo 形式(rev_to_dpo と同じスキーマ)の平置きプールと
   task_meta.json を書く。

方針(本気の選定):
  1. 律速は時間切れ(300 step)なので、各 (task, init) で step の短い順に K 本。init 25 通り全部を残す
     (公式評価は 25 init 固定。init の偏りを作らない)。
  2. タスク間は同数(cap)。two mugs は倍率で縮まないので 1.0x と同じ速度帯だが、短い順に採って速度側へ寄せる。
  3. 倍率の優先: m20 > m15 > 1.0x。red mug は m20 の歩留まりが低いので m15 で補う。
  4. 衝突・失敗は採取時に除外済み(成功のみ保存)。holdout の stem は除外。
  5. 行動レンジは OFT の q01/q99 に対して y 軸だけ最大 7% 超(select 時に警告として集計、除外はしない)。

使い方: select_t3oft.py --out work/data_t3oft --cap 640 --k-per-init 26
"""
import argparse
import collections
import json
import struct
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
SRC = {  # (優先順) ラベル: プールのディレクトリ(再帰で npz を拾う)
    "m20_mac": R / "work/pool_t3_fast_m20",
    "m20_pod": R / "work/pool_rp/pool_t3_fast_rp",   # *_m20 と *_m15 が混在 → ディレクトリ名で判別
    "m15_mac": R / "work/pool_t3_fast_m15",
}
Q01 = np.array([-0.688, -0.809, -0.938, -0.113, -0.164, -0.204])
Q99 = np.array([0.938, 0.871, 0.938, 0.124, 0.193, 0.345])


def pack_jpegs(objs) -> np.ndarray:
    buf = b"".join(struct.pack("<I", len(bytes(j))) + bytes(j) for j in objs)
    return np.frombuffer(buf, dtype=np.uint8)


def scale_of(f: Path) -> str:
    n = f.parent.name + "/" + f.name
    return "m20" if "m20" in n else ("m15" if "m15" in n else "m10")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    # ★ 被覆戦略(2026-09-09)。旧 4 タスクの速いデモ用に SRC がハードコードされていたので、
    #   広い逆転タスクのプール(work/pool_t3_broad)を渡せるようにする。
    #   広い方は 1 (task, init) につき 1 本しか無いので、選定でなく**全部詰める**動作になる。
    ap.add_argument("--src", default="", help="カンマ区切りのプール。指定すると SRC を置き換える")
    ap.add_argument("--cap", type=int, default=640, help="タスクあたりの上限本数")
    ap.add_argument("--k-per-init", type=int, default=26, help="(task, init) あたりの上限(短い順)")
    ap.add_argument("--exclude", default=str(R / "work/evalcfg/t3_holdout_stems.txt"))
    ap.add_argument("--prefer", default="m20,m15", help="倍率の優先順(この順に埋める)")
    a = ap.parse_args()
    if a.src:
        globals()["SRC"] = {f"src{i}": Path(s.strip()) for i, s in enumerate(a.src.split(",")) if s.strip()}
        print(f"★ プールを差し替え: {list(globals()['SRC'].values())}")
    excl = set()
    if Path(a.exclude).exists():
        excl = {l.strip() for l in Path(a.exclude).read_text().splitlines() if l.strip()}
    prefer = a.prefer.split(",")

    # 1) 候補を列挙(画像は読まない)
    cands = collections.defaultdict(list)   # task_id → [(scale_rank, steps, file, ep_index, init, jitter)]
    files = []
    for lab, d in SRC.items():
        if d.exists():
            files += sorted(d.rglob("*.npz"))
    info = {}
    for f in files:
        sc = scale_of(f)
        # ★ --src で広い逆転タスクのプールを渡した場合、ファイル名に倍率(_m20/_m15)が無い。
        #   倍率で絞る意味も無い(1 (task,init) につき 1 本しか無い)ので、フィルタを外す。
        if a.src:
            sc = prefer[0]
        elif sc not in prefer:
            continue
        z = np.load(f, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        tid = m["task_id"]
        if tid in excl:
            continue
        info[tid] = {"instruction": m["instruction"], "category": m.get("category", "Track3 Reversal")}
        for e in m["episodes"]:
            i = e["ep"]
            if f"action_{i}" not in z.files:
                continue
            init = e.get("init", -1)
            cands[tid].append((prefer.index(sc), int(e["steps"]), f, i, init, float(e.get("jitter", 0) or 0)))
    if not cands:
        print("★ 候補 0", file=sys.stderr); return 1

    # 2) 選定: (task, init) ごとに「倍率優先 → 短い順」で k 本、タスク cap まで
    chosen = {}
    report = []
    for tid, rows in sorted(cands.items()):
        by_init = collections.defaultdict(list)
        for r in rows:
            by_init[r[4]].append(r)
        pick = []
        for init, rs in by_init.items():
            rs.sort(key=lambda r: (r[0], r[1]))
            pick += rs[: a.k_per_init]
        # init 間で均すため、init ごとの順位でラウンドロビン → cap で切る
        by_init2 = collections.defaultdict(list)
        for r in sorted(pick, key=lambda r: (r[0], r[1])):
            by_init2[r[4]].append(r)
        rr, out = [], []
        inits = sorted(by_init2)
        k = 0
        while len(out) < a.cap and any(len(by_init2[i]) > k for i in inits):
            for i in inits:
                if len(by_init2[i]) > k and len(out) < a.cap:
                    out.append(by_init2[i][k])
            k += 1
        chosen[tid] = out
        st = [r[1] for r in out]
        sc = collections.Counter(prefer[r[0]] for r in out)
        all_st = [r[1] for r in rows]
        report.append(f"{tid[:58]:58s} 候補 {len(rows):4d}(中央 {int(np.median(all_st))}) → 採用 {len(out):3d} "
                      f"(中央 {int(np.median(st))} / 最長 {max(st)}) init {len(by_init2)} 通り 倍率 {dict(sc)}")

    # 3) 書き出し(タスクごとに 1 npz、dpo スキーマ)。行動レンジの超過も数える
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta_all = {}
    n_tot = 0; n_out = 0; n_el = 0
    for tid, rows in chosen.items():
        payload = {}; eps = []
        cache = {}
        for j, (rank, steps, f, i, init, jit) in enumerate(rows):
            if f not in cache:
                cache = {f: np.load(f, allow_pickle=True)}   # 1 ファイルずつ(RAM 節約)
            z = cache[f]
            fr, wr = z[f"front_{i}"], z[f"wrist_{i}"]
            payload[f"front_{j}"] = pack_jpegs(fr) if fr.dtype == object else fr
            payload[f"wrist_{j}"] = pack_jpegs(wr) if wr.dtype == object else wr
            payload[f"state_{j}"] = np.asarray(z[f"state_{i}"], np.float32)
            act = np.asarray(z[f"action_{i}"], np.float32)
            payload[f"action_{j}"] = act
            o = (act[:, :6] < Q01) | (act[:, :6] > Q99); n_out += int(o.sum()); n_el += act[:, :6].size
            eps.append({"seed": int(j), "success": True, "collided": False, "steps": int(steps),
                        "init": int(init) if init is not None else -1, "jitter": jit,
                        "scale": prefer[rank], "src": f"{f.parent.name}/{f.name}", "src_ep": int(i)})
            n_tot += 1
        payload["meta"] = json.dumps({"task_id": tid, "category": info[tid]["category"],
                                      "instruction": info[tid]["instruction"], "round": 0, "seed0": 0,
                                      "harvest": "select_t3oft", "episodes": eps})
        np.savez_compressed(out / f"t3oft__{tid}.npz", **payload)
        meta_all[tid] = {"suite": "libero_10", "category": info[tid]["category"]}
    (out / "task_meta.json").write_text(json.dumps(meta_all))
    # SELECT.json(多重度 1)があると convert_data は damp(libero_10 を半分)や boost を掛けない
    sel = {f"t3oft__{tid}.npz": {str(j): 1 for j in range(len(rows))} for tid, rows in chosen.items()}
    (out / "SELECT.json").write_text(json.dumps(sel))
    rep = "\n".join(report) + f"\n合計 {n_tot} 本 / q01-q99 超過 {100*n_out/max(n_el,1):.2f}% (運動 6 次元の要素比)\n"
    (out / "SELECT.md").write_text(rep)
    print(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
