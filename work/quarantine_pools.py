#!/usr/bin/env python3
"""使わないデータを `_unused/` 以下へ分ける(2026-09-29、ユーザーの指示)。

使うデータは今のパスのまま(r2_legs / make_mix の参照を壊さない)。使わないものだけを移す:
  _unused/servo/<pool>/...                       servo 短縮版(bang-bang。09/24 に学習から外した)
  _unused/duplicate/<pool>/...                   中身(SHA256)が他の場所と同一のファイル。正本 1 つを残す
  _unused/defective/<理由>/<pool>/...            ファイル単位の不良品
      ruler_leak       物差しの task_id(id 一致だけ除外の方針)
      ol_moved_prefix  09/01 の register 修正前に集めた Objects Layout 移動型(元の init のまま OL の札)
エピソード単位の不良(失敗・衝突・時間切れ・同一行動列)はファイルを割れないので残し、make_mix で落とす。
HF はサーバ側コピー + 元の削除を 1 コミットで行う(再アップロード無し、LFS の実体は共有、戻せる)。手元は rename。
既定は計画の表示だけ。--apply で実行し、records/2026-09-29/unused_moves.csv に 1 行ずつ残す。
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "oft_gpu"))
sys.path.insert(0, str(R / "work"))
from rp_pick_tasks import base_of  # noqa: E402

TOK = {"HF_DATA_USER/parc2026-data": Path.home() / ".hf_token_data", "HF_DATA2_USER/parc2026-data2": Path.home() / ".hf_token_data2"}
# R2 で使うプール(この中だけ不良品を探す)。値は repo 内のパス
R2_POOLS = {
    "HF_DATA2_USER/parc2026-data2": ["dpo_data", "pool_mac_t12", "pool_mac_t12_pi", "pool_mac_t12_rb", "pool_mac_t12_pi_rb"],
    "HF_DATA_USER/parc2026-data": ["pool_pi05", "pool_oft", "pool_t2boost", "pool_fast_t12", "pool_fast_struct",
                           "pool_rp/pool_self_oft", "pool_rp/pool_kick_camera", "pool_rp/pool_kick_noise",
                           "pool_rp/pool_kick_objects", "pool_rp/pool_kick_ris", "pool_rp/pool_kick_background",
                           "pool_rp/pool_rp_oft_objects", "pool_rp/pool_rp_pi_objects", "pool_rp/pool_rp_oft_camera",
                           "pool_rp/pool_rp_oft_noise", "pool_rp/pool_rp_pi_noise"],
}
LOCAL_R2 = ["pool_mac_t12", "pool_mac_t12_pi", "pool_mac_t12_rb", "pool_mac_t12_pi_rb", "pool_l90_replay", "pool_l90_replay_ol"]
PRE_OL_FIX = {"dpo_data", "pool_pi05", "pool_oft", "pool_t2boost"}
STEP_LIMIT = 300   # ★ 09/29 ユーザーの指示。本選の上限
OL_MOVED = re.compile(r"_level\d+_sample\d+|_moved_")
stem = lambda t: f"{t[:72]}_{hashlib.sha1(t.encode()).hexdigest()[:8]}"


def load_sets():
    ev = R / "work/evalcfg"
    ruler = set()
    for f in ("t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt", "l90r_cand.txt", "l90r_ol_tasks.txt", "l90b_tasks.txt"):
        if (ev / f).exists():
            ruler |= {l.strip() for l in open(ev / f) if l.strip()}
    for f in ("eval_set_7cat.csv", "eval_set_7cat_confirm.csv", "eval_set_noise_strat.csv"):
        p = R / "work/eval7" / f
        if p.exists():
            ruler |= {r["task_id"] for r in csv.DictReader(open(p))}
    unsolv = set()
    for f in ("unsolvable_base.txt", "l90_unsolvable_base.txt"):
        if (ev / f).exists():
            unsolv |= {l.strip() for l in open(ev / f) if l.strip()}
    return ruler, unsolv


def meta_of(repo, path):
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=TOK[repo].read_text().strip())
    with fs.open(f"datasets/{repo}/{path}", "rb", block_size=256 * 1024) as fh:
        z = np.load(fh, allow_pickle=True)
        return json.loads(str(z["meta"]))


def classify_file(pool, name, meta, ruler, unsolv):
    """ファイル単位の不良品の理由。無ければ None。"""
    tid = meta.get("task_id", "")
    sp = meta.get("speed")
    if sp is not None and abs(float(sp) - 1.0) > 1e-6:
        return "servo"          # ★ 09/29 監査: pool_fast_t12 / pool_fast_struct の中に servo(1.5/2.0 倍の閉ループ追従)が 4 割混ざっていた
    if tid in ruler:
        return "ruler_leak"
    # ★ 09/29: 「解けない基タスク」は不良品にしない。1mm 判定を通った採用エピソードは、その配置では衝突なしに解けた証拠
    if pool.split("/")[-1] in PRE_OL_FIX and meta.get("category") == "Objects Layout" and OL_MOVED.search(tid):
        return "ol_moved_prefix"
    return None


MIRROR = ("pool_mac_t12", "pool_mac_t12_pi", "pool_mac_t12_rb", "pool_mac_t12_pi_rb", "pool_servo_t12")


def mirror_local(moves):
    """HF で移すファイルの手元の写しも同じ階層へ移す行を足す。
    ★ work/hf_upload_r2.sh は手元の Mac プールを upload_folder で丸ごと上げ直すので、手元に残すと HF に戻ってくる
    (重複 35 本など、手元の走査では拾わない理由の分)。"""
    have = {m[2] for m in moves if m[0] == "local"}
    add = []
    for m in moves:
        if not m[0].startswith("hf:") or m[1].split("/")[0] not in MIRROR:
            continue
        src, dst = f"work/{m[2]}", f"work/{m[3]}"
        if src in have or any(src.startswith(h + "/") for h in have) or not (R / src).exists():
            continue
        add.append(("local", m[1], src, dst, m[4], m[5]))
    return add


def read_plan(path):
    """dry-run が書いた .plan.csv を (moves, splits) に戻す。走査(HF の meta 読み 2 時間余り)をやり直さない。"""
    moves, splits = [], []
    for r in csv.DictReader(open(path)):
        if r["reason"].startswith("over300_split:"):
            splits.append((r["where"], r["pool"], r["src"], r["dst"],
                           [int(x) for x in r["reason"].split(":", 1)[1].split(",")]))
        else:
            moves.append((r["where"], r["pool"], r["src"], r["dst"], r["reason"], r["sha256"]))
    return moves, splits


def scan(ruler, unsolv):
    from huggingface_hub import HfApi
    from concurrent.futures import ThreadPoolExecutor
    moves = []   # (where, pool, src, dst, reason, sha)
    splits = []  # (where, pool, src, dst, 外すエピソード番号)  ★ 300 step 超が一部だけのファイル
    errs = []    # (where, path, 例外)  ★ 読めなかったファイルは黙って「正常」扱いにしない

    # ---------- HF ----------
    for repo, tokp in TOK.items():
        api = HfApi(token=tokp.read_text().strip())
        files = [f for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True)
                 if f.path.endswith(".npz") and not f.path.startswith("_unused/")]
        sha = {f.path: (f.lfs.sha256 if getattr(f, "lfs", None) else None) for f in files}
        pool_of = lambda p: "/".join(p.split("/")[:2]) if p.startswith("pool_rp/") else p.split("/")[0]
        # servo
        for p in sha:
            if pool_of(p).startswith("pool_servo"):
                moves.append(("hf:" + repo, pool_of(p), p, f"_unused/servo/{p}", "servo", sha[p]))
        taken = {m[2] for m in moves}
        # 不良品(R2 のプールだけ meta を読む)
        r2 = set(R2_POOLS.get(repo, []))
        cand = [p for p in sha if pool_of(p) in r2 and p not in taken]
        def job(p):
            for k in range(3):
                try:
                    m = meta_of(repo, p)
                    over = {i for i, e in enumerate(m.get("episodes", [])) if int(e.get("steps") or 0) > STEP_LIMIT}
                    return p, classify_file(pool_of(p), p.split("/")[-1], m, ruler, unsolv), over, len(m.get("episodes", []))
                except Exception as ex:
                    err = repr(ex)[:200]
            return p, "read_err:" + err, set(), 0
        print(f"{repo}: meta を読む {len(cand)} 本", flush=True)
        with ThreadPoolExecutor(6) as ex:   # ★ 16 だと HF が 429(監査と重なると特に)
            for j, (p, why, over, n) in enumerate(ex.map(job, cand), 1):
                if j % 1000 == 0:
                    print(f"  {repo}: {j}/{len(cand)}", flush=True)
                if why and why.startswith("read_err:"):
                    errs.append(("hf:" + repo, p, why[9:]))
                elif why == "servo":
                    moves.append(("hf:" + repo, pool_of(p), p, f"_unused/servo/{p}", "servo", sha[p]))
                elif why:
                    moves.append(("hf:" + repo, pool_of(p), p, f"_unused/defective/{why}/{p}", why, sha[p]))
                elif over and len(over) == n:     # 全エピソードが 300 step 超 → ファイルごと
                    moves.append(("hf:" + repo, pool_of(p), p, f"_unused/defective/over300/{p}", "over300", sha[p]))
                elif over:                         # 一部だけ → ファイルを割る
                    splits.append(("hf:" + repo, pool_of(p), p, f"_unused/defective/over300/{p}", sorted(over)))
        taken = {m[2] for m in moves}
        # 重複: 同じ SHA256 の 2 本目以降。正本は R2 プール > 名前に _flat/_bak/_old/_pilot の無いもの > 辞書順
        def rank(p):
            pl = pool_of(p)
            return (0 if pl in r2 else 1, 1 if re.search(r"_flat|_bak|_old|_pilot|_smoke", pl) else 0, p)
        by = collections.defaultdict(list)
        for p, h in sha.items():
            if h and p not in taken:
                by[h].append(p)
        for h, ps in by.items():
            if len(ps) < 2:
                continue
            ps.sort(key=rank)
            for p in ps[1:]:
                moves.append(("hf:" + repo, pool_of(p), p, f"_unused/duplicate/{p}", f"duplicate_of:{ps[0]}", h))

    # ---------- 手元 ----------
    lw = R / "work"
    for d in sorted(lw.glob("pool_servo*")):
        moves.append(("local", d.name, str(d.relative_to(R)), f"work/_unused/servo/{d.name}", "servo", ""))
    for pool in LOCAL_R2:
        for f in sorted((lw / pool).glob("*.npz")):
            try:
                m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
            except Exception as ex:
                errs.append(("local", str(f.relative_to(R)), repr(ex)[:200]))
                continue
            why = classify_file(pool, f.name, m, ruler, unsolv)
            over = {i for i, e in enumerate(m.get("episodes", [])) if int(e.get("steps") or 0) > STEP_LIMIT}
            dst_over = f"work/_unused/defective/over300/{pool}/{f.name}"
            if why == "servo":
                moves.append(("local", pool, str(f.relative_to(R)), f"work/_unused/servo/{pool}/{f.name}", "servo", ""))
            elif why:
                moves.append(("local", pool, str(f.relative_to(R)), f"work/_unused/defective/{why}/{pool}/{f.name}", why, ""))
            elif over and len(over) == len(m.get("episodes", [])):
                moves.append(("local", pool, str(f.relative_to(R)), dst_over, "over300", ""))
            elif over:
                splits.append(("local", pool, str(f.relative_to(R)), dst_over, sorted(over)))
    return moves, splits, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--from-plan", action="store_true", help="--apply 用。走査をやり直さず直前の dry-run の .plan.csv を実行する")
    ap.add_argument("--skip-hf-split", action="store_true", help="HF 上のファイルの分割(ダウンロードが要る)だけ後回しにする")
    ap.add_argument("--only-hf-split", action="store_true", help="後回しにした HF 上のファイルの分割だけを行う")
    a = ap.parse_args()
    from huggingface_hub import HfApi, CommitOperationCopy, CommitOperationDelete
    ruler, unsolv = load_sets()
    out = R / "records/2026-09-29/unused_moves.csv"
    errs = []
    if a.from_plan:
        if not a.apply:
            sys.exit("--from-plan は --apply と一緒に使う")
        moves, splits = read_plan(out.with_suffix(".plan.csv"))
        print(f"計画を読んだ: 移動 {len(moves)} / 分割 {len(splits)}({out.with_suffix('.plan.csv')})")
        # 途中で止まったら続きから: 台帳に載った (where, src) は済みとして飛ばす
        done = {(r["where"], r["src"]) for r in csv.DictReader(open(out))} if out.exists() else set()
        if done:
            n0 = len(moves) + len(splits)
            moves = [m for m in moves if (m[0], m[2]) not in done]
            splits = [sp for sp in splits if (sp[0], sp[2]) not in done]
            print(f"台帳で済み {n0 - len(moves) - len(splits)} 本を飛ばす")
    else:
        moves, splits, errs = scan(ruler, unsolv)
    mir = mirror_local(moves)
    if mir:
        print(f"手元の写しも移す: {len(mir)} 本 " + str(dict(collections.Counter((m[1], m[4].split(':')[0]) for m in mir))))
        moves += mir
    if a.skip_hf_split:
        print(f"HF 上の分割 {sum(1 for sp in splits if sp[0] != 'local')} 本は後回し(--only-hf-split で実行)")
        splits = [sp for sp in splits if sp[0] == "local"]
    if a.only_hf_split:
        moves, splits = [], [sp for sp in splits if sp[0] != "local"]
    if errs:
        with open(out.with_suffix(".read_err.csv"), "w", newline="") as fh:
            csv.writer(fh).writerows(errs)
        print(f"★ 読めなかったファイル {len(errs)} 本(移動対象かどうか判定できていない)→ {out.with_suffix('.read_err.csv')}")

    c = collections.Counter((w.split(":")[0] + ":" + (w.split(":")[1] if ":" in w else ""), r.split(":")[0]) for w, _, _, _, r, _ in moves)
    print("計画:")
    for (w, r), n in sorted(c.items()):
        print(f"  {w:32s} {r:18s} {n:6d}")
    byp = collections.Counter((m[1], m[4].split(":")[0]) for m in moves)
    print("プール別:")
    for (p, r), n in sorted(byp.items()):
        print(f"  {p:34s} {r:18s} {n:6d}")
    ns = collections.Counter(sp[1] for sp in splits)
    print(f"割るファイル(300 step 超が一部): {len(splits)} 本 / 外すエピソード {sum(len(sp[4]) for sp in splits)} 本")
    for p, n in sorted(ns.items()):
        print(f"  {p:34s} over300_split       {n:6d} ファイル")
    if not a.apply:
        with open(out.with_suffix(".plan.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["where", "pool", "src", "dst", "reason", "sha256"]); w.writerows(moves)
            w.writerows([(sp[0], sp[1], sp[2], sp[3], "over300_split:" + ",".join(map(str, sp[4])), "") for sp in splits])
        print(f"(計画のみ。{out.with_suffix('.plan.csv')} に書いた。実行は --apply)")
        return
    # 実行
    with open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(["where", "pool", "src", "dst", "reason", "sha256"])
        for repo in TOK:
            ms = [m for m in moves if m[0] == "hf:" + repo]
            api = HfApi(token=TOK[repo].read_text().strip())
            for i in range(0, len(ms), 500):
                batch = ms[i:i + 500]
                ops = [CommitOperationCopy(src_path_in_repo=m[2], path_in_repo=m[3]) for m in batch] + \
                      [CommitOperationDelete(path_in_repo=m[2]) for m in batch]
                api.create_commit(repo, operations=ops, repo_type="dataset",
                                  commit_message=f"_unused へ分離 {len(batch)} 本(不良品・重複・servo)")
                w.writerows(batch); fh.flush()
                print(f"  {repo}: {i + len(batch)}/{len(ms)} 移動", flush=True)
        for m in moves:
            if m[0] != "local":
                continue
            src, dst = R / m[2], R / m[3]
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.rename(src, dst)
            w.writerow(m); fh.flush()
        import tempfile
        from huggingface_hub import hf_hub_download, CommitOperationAdd
        from npz_split import split_npz, save
        for repo in TOK:
            ss = [sp for sp in splits if sp[0] == "hf:" + repo]
            api = HfApi(token=TOK[repo].read_text().strip())
            for i in range(0, len(ss), 10):   # 一時領域 ≤ 10 本 × (元+残す+外す)
                ops, rows = [], []
                with tempfile.TemporaryDirectory() as td:
                    for sp in ss[i:i + 10]:
                        lp = hf_hub_download(repo, sp[2], repo_type="dataset", token=TOK[repo].read_text().strip(), local_dir=td)
                        keep, move = split_npz(lp, set(sp[4]))
                        kp, mp = Path(td) / "k" / sp[2], Path(td) / "m" / sp[2]
                        save(keep, kp); save(move, mp)
                        ops += [CommitOperationAdd(path_in_repo=sp[2], path_or_fileobj=str(kp)),
                                CommitOperationAdd(path_in_repo=sp[3], path_or_fileobj=str(mp))]
                        rows.append((sp[0], sp[1], sp[2], sp[3], "over300_split:" + ",".join(map(str, sp[4])), ""))
                    api.create_commit(repo, operations=ops, repo_type="dataset",
                                      commit_message=f"300 step 超のエピソードを _unused/defective/over300 へ分割 {len(rows)} ファイル")
                w.writerows(rows); fh.flush()
                print(f"  {repo}: 分割 {i + len(rows)}/{len(ss)}", flush=True)
        for sp in [sp for sp in splits if sp[0] == "local"]:
            keep, move = split_npz(R / sp[2], set(sp[4]))
            save(move, R / sp[3]); save(keep, R / sp[2])
            w.writerow((sp[0], sp[1], sp[2], sp[3], "over300_split:" + ",".join(map(str, sp[4])), "")); fh.flush()
    print("QUARANTINE_DONE")


if __name__ == "__main__":
    main()
