#!/usr/bin/env python3
"""r2_prep_data.sh の中身: マニフェスト(work/evalcfg/r2_manifest.json)との照合と、版を固定した取得(2026-09-30)。

    python r2_prep_data.py need  <manifest> <D>        取得が要る量(GB)を出す(照合済みのプールは数えない)
    python r2_prep_data.py fetch <manifest> <D> <P>    照合が通らないプールだけ取り直して照合する
環境変数 R2_PREP_ONLY=プール名,...  で一部だけ(試走用)。
"""
import json
import os
import shutil
import sys
import time


def pools(man):
    only = {x for x in os.environ.get("R2_PREP_ONLY", "").split(",") if x}
    for repo, r in man["repos"].items():
        for n, p in r["pools"].items():
            if not only or n in only:
                yield repo, r["revision"], n, p


def verify(d, files):
    """None なら一致。ファイル名の集合とサイズがマニフェストと完全に同じか(余分があっても不一致)。"""
    if not os.path.isdir(d):
        return "無い"
    names = [f for f in os.listdir(d) if f.endswith(".npz")]
    # ★ 09/30(点検): 古い huggingface_hub(< 0.23)の local_dir 取得は大きいファイルをキャッシュ(インスタンスと共に消える)への
    #   symlink にする。getsize は symlink の先を見るので照合は通り、次のインスタンスで宙に浮く。symlink は不一致として数える
    links = [f for f in names if os.path.islink(os.path.join(d, f))]
    have = {f: os.path.getsize(os.path.join(d, f)) for f in names if f not in links}
    miss = [f for f in files if f not in have and f not in links]
    extra = [f for f in have if f not in files]
    bad = [f for f, s in files.items() if f in have and have[f] != s]
    if miss or extra or bad or links:
        return f"不足 {len(miss)} / 余分 {len(extra)} / サイズ違い {len(bad)} / symlink {len(links)}"
    return None


def materialize(d):
    """★ 09/30: d の中の symlink を実体のファイルに置き換える(取得直後に。キャッシュが消えても残るように)。"""
    n = 0
    for f in os.listdir(d):
        fp = os.path.join(d, f)
        if os.path.islink(fp):
            tmp = fp + ".part"
            shutil.copyfile(os.path.realpath(fp), tmp)
            os.replace(tmp, fp)
            n += 1
    return n


def reusable(D, n, files):
    """別のマニフェストで用意した置き場(pools_r2_<別 id>/<n>)に、今のマニフェストと完全に一致するものがあれば返す。
    変わっていないプールは取り直さずに移す(マニフェストを更新するたびに 60GB を落とし直さない)。"""
    base = os.path.dirname(os.path.abspath(D))
    for sib in sorted(os.listdir(base)):
        d = os.path.join(base, sib, n)
        if sib.startswith("pools_r2_") and os.path.join(base, sib) != os.path.abspath(D) and verify(d, files) is None:
            return d
    return None


def need(man, D):
    return sum(p["bytes"] for _, _, n, p in pools(man)
               if verify(os.path.join(D, n), p["files"]) is not None and reusable(D, n, p["files"]) is None)


def fetch(man, D, P):
    from huggingface_hub import snapshot_download
    tok = {"HF_DATA_USER/parc2026-data": open(os.path.join(P, ".hf_token_data")).read().strip(),
           "HF_DATA2_USER/parc2026-data2": open(os.path.join(P, ".hf_token_data2")).read().strip()}
    dl = os.path.join(D, "_dl")
    for repo, rev, n, p in pools(man):
        d = os.path.join(D, n)
        if verify(d, p["files"]) is None:
            print(f"  {n}: 照合済み({p['n']} ファイル)", flush=True)
            continue
        old = reusable(D, n, p["files"])
        if old:
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.rename(old, d)
            print(f"  {n}: 前の置き場と同一なので移した({old.split(os.sep)[-2]} から、{p['n']} ファイル)", flush=True)
            continue
        t = time.time()
        for k in range(3):
            try:
                snapshot_download(repo, repo_type="dataset", revision=rev, token=tok[repo],
                                  allow_patterns=[p["path"] + "/*"], local_dir=dl, max_workers=8)
                break
            except Exception as ex:
                print(f"  {n}: 取得失敗 {type(ex).__name__} {str(ex)[:120]} → 再試行 {k + 1}", flush=True)
                time.sleep(60)
        src = os.path.join(dl, p["path"])
        if not os.path.isdir(src):
            raise SystemExit(f"★ {n}: 取得できなかった({repo}@{rev[:10]}:{p['path']})")
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.rename(src, d)
        n_l = materialize(d)
        if n_l:
            print(f"  {n}: symlink {n_l} 個を実体のファイルに置き換えた(古い huggingface_hub の local_dir 取得)", flush=True)
        why = verify(d, p["files"])
        if why:
            raise SystemExit(f"★ {n}: マニフェストと合わない({why})")
        print(f"  {n}: {p['n']} ファイル {p['bytes'] / 1e9:.2f} GB 照合 OK({time.time() - t:.0f} 秒)", flush=True)
    shutil.rmtree(dl, ignore_errors=True)


if __name__ == "__main__":
    cmd, man_path, D = sys.argv[1:4]
    man = json.load(open(man_path))
    if cmd == "need":
        print(f"{need(man, D) / 1e9:.1f}")
    elif cmd == "check":
        # ★ 09/30(点検): 置き場が今のマニフェストと完全に一致するか(プールごと)。need の GB 表示は数ファイルの欠けを 0.0 に丸めるので判定に使わない
        bad = [(n, verify(os.path.join(D, n), p["files"])) for _, _, n, p in pools(man)]
        bad = [(n, why) for n, why in bad if why is not None]
        for n, why in bad:
            print(f"  {n}: {why}")
        print("OK" if not bad else f"不一致 {len(bad)} プール")
        sys.exit(0 if not bad else 1)
    elif cmd == "fetch":
        fetch(man, D, sys.argv[4])
    else:
        raise SystemExit(f"不明なコマンド {cmd}")
