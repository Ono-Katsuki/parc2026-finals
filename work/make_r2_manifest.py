#!/usr/bin/env python3
"""R2 の学習データを HF の版(commit)ごと固定するマニフェストを作る(2026-09-30)。

ユーザーの指示。box の r2_fetch_dir は「手元に下限本数以上あれば
取り直さない」判定だったので、分離(_unused)前の版や LIBERO-90 追加前の版をそのまま使えてしまう。
このマニフェストに版とファイル名・サイズを固定し、box は oft_gpu/r2_prep_data.sh で
$P/pools_r2_<id>/ に取り直して照合してから学習する(古いプール・配合・控えは使わない)。

    ./venv/bin/python work/make_r2_manifest.py        → work/evalcfg/r2_manifest.json
"""
import hashlib
import json
import time
from pathlib import Path

from huggingface_hub import HfApi

R = Path(__file__).resolve().parents[1]
TOK = {"HF_DATA_USER/parc2026-data": Path.home() / ".hf_token_data", "HF_DATA2_USER/parc2026-data2": Path.home() / ".hf_token_data2"}
# (プール名, repo, repo 内パス)。oft_gpu/r2_legs.sh の r2_srcs が使うものだけ(dpo_data は R2 のどのレッグも使わない)
POOLS = [
    ("pool_hrep_lp", "HF_DATA2_USER/parc2026-data2", "pool_hrep_lp"),
    ("pool_l90_replay", "HF_DATA2_USER/parc2026-data2", "pool_l90_replay"),
    ("pool_l90_replay_ol", "HF_DATA2_USER/parc2026-data2", "pool_l90_replay_ol"),
    ("pool_mac_t12", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12"),
    ("pool_mac_t12_pi", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_pi"),
    ("pool_mac_t12_rb", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_rb"),
    ("pool_mac_t12_pi_rb", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_pi_rb"),
    ("pool_pi05", "HF_DATA_USER/parc2026-data", "pool_pi05"),
    ("pool_oft", "HF_DATA_USER/parc2026-data", "pool_oft"),
    ("pool_t2boost", "HF_DATA_USER/parc2026-data", "pool_t2boost"),
    ("pool_fast_t12", "HF_DATA_USER/parc2026-data", "pool_fast_t12"),
    ("pool_fast_struct", "HF_DATA_USER/parc2026-data", "pool_fast_struct"),
] + [(p, "HF_DATA_USER/parc2026-data", f"pool_rp/{p}") for p in (
    "pool_self_oft", "pool_kick_camera", "pool_kick_noise", "pool_kick_objects", "pool_kick_ris",
    "pool_kick_background", "pool_rp_oft_objects", "pool_rp_pi_objects",
    # ★ 09/30(点検): R2 の計画(records/2026-09-18/r2_plan.md「pool_rp 残り」)に入っていたのに、09/18 の実装で抜けていた 3 プール。
    #   make_mix の白リストには登録済み・09/29 の監査済み(物差し漏れ 4 本は _unused へ)・形式と区切り周期(OFT 8 / π 10)も確認
    "pool_rp_oft_camera", "pool_rp_oft_noise", "pool_rp_pi_noise")]
# ★ 09/30: 任意のプール(HF に無ければ飛ばす)。RIS の寄せ+再生(replay_fast --ris-approach)。oft_gpu/r2_legs.sh の R2_OPTIONAL と揃える
OPTIONAL = [("pool_l90_ris", "HF_DATA2_USER/parc2026-data2", "pool_l90_ris"), ("pool_hrep_ris", "HF_DATA2_USER/parc2026-data2", "pool_hrep_ris"),
            ("pool_shift_l90", "HF_DATA2_USER/parc2026-data2", "pool_shift_l90"), ("pool_shift_lp", "HF_DATA2_USER/parc2026-data2", "pool_shift_lp"),
            ("pool_hrep_ol", "HF_DATA2_USER/parc2026-data2", "pool_hrep_ol"),   # ★ 09/30 LIBERO-plus の物体配置(追加型)の人手再生
            ("pool_lang_swap", "HF_DATA2_USER/parc2026-data2", "pool_lang_swap"),   # ★ 10/02 籠の 4 種類の手本(r2lang / r2laux / r2lcon だけが使う。R2_OPTIONAL には入れない)
            ("pool_lang_probe", "HF_DATA2_USER/parc2026-data2", "pool_lang_probe"),   # ★ 10/02 プローブ用(学習から外した 10 変種)
            ("pool_l90_annot", "HF_DATA2_USER/parc2026-data2", "pool_l90_annot"),   # ★ 10/02 LIBERO-90 の注釈付き再生(補助課題だけ)
            ("pool_mac_t12_objpos", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_objpos"),   # ★ 10/02 R1 自身の例の物の位置の注釈(annotate_replay)
            ("pool_mac_t12_rb_objpos", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_rb_objpos"),   # ★ 10/02 同上(rb)
            ("pool_mac_t12_deep", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_deep"),   # ★ 10/02 夜 R1 の深掘り(成否が分かれた 120 タスク × 別の配置 8 本、r2lang 系だけが使う)
            ("pool_mac_t12_deep_objpos", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_deep_objpos"),   # ★ 10/02 夜 同上の注釈
            # ★ 10/04 π 自身の走行の物の位置の注釈(r2t1c / r2t2c の補助課題、成功のみ・言葉カテゴリ除外)
            ("pool_mac_t12_pi_objpos", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_pi_objpos"),
            ("pool_mac_t12_pi_rb_objpos", "HF_DATA2_USER/parc2026-data2", "pool_mac_t12_pi_rb_objpos")]
# ★ 09/30 摂動の組み合わせ(pool_combo_l90 / pool_combo_lp、T3 向けの候補)は既定では入れない(ユーザー)。使うときは上に戻す(r2_legs の R2_USE_COMBO=1 と組)


def main():
    repos = {}
    for repo in sorted({r for _, r, _ in POOLS}):
        api = HfApi(token=TOK[repo].read_text().strip())
        rev = api.dataset_info(repo).sha
        files = {}
        for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True, revision=rev):
            if getattr(f, "size", None) is not None and f.path.endswith(".npz"):
                files[f.path] = f.size
        pools = {}
        for name, r, path in POOLS + OPTIONAL:
            if r != repo:
                continue
            fs = {p.split("/")[-1]: s for p, s in files.items() if p.startswith(path + "/") and p.count("/") == path.count("/") + 1}
            if not fs and (name, r, path) in OPTIONAL:
                print(f"  (任意のプール {name} は HF に無いので入れない)")
                continue
            if not fs:
                raise SystemExit(f"★ {repo}:{path} にファイルが無い")
            pools[name] = {"path": path, "n": len(fs), "bytes": sum(fs.values()), "files": dict(sorted(fs.items()))}
        repos[repo] = {"revision": rev, "pools": pools}
    body = json.dumps(repos, sort_keys=True, ensure_ascii=False)
    man = {"id": hashlib.sha1(body.encode()).hexdigest()[:10], "created": time.strftime("%Y-%m-%d %H:%M"), "repos": repos}
    out = R / "work/evalcfg/r2_manifest.json"
    out.write_text(json.dumps(man, ensure_ascii=False, indent=1))
    tot_n = sum(p["n"] for r in repos.values() for p in r["pools"].values())
    tot_b = sum(p["bytes"] for r in repos.values() for p in r["pools"].values())
    print(f"マニフェスト {man['id']}: {sum(len(r['pools']) for r in repos.values())} プール / {tot_n} ファイル / {tot_b / 1e9:.1f} GB → {out}")
    for repo, r in repos.items():
        print(f"  {repo} @ {r['revision'][:10]}")
        for name, p in r["pools"].items():
            print(f"    {name:22s} {p['n']:6d} {p['bytes'] / 1e9:6.2f} GB")


if __name__ == "__main__":
    main()
