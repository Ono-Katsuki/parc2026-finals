#!/bin/bash
# ★ 11/02 次の箱の T1: r3t1ms3 = T1 の候補 r3t1ms 14k(memG 363、提出用 zip sha 73f0344e)から、まだ見せていない手本(ラメキン 69・DAgger の直し 約 87)を
#   重くした配合で続ける。記録 records/2026-10-30/r3x.md「11/02 朝」。ユーザーの指示(学習率と step をこちらで決めた)。
#   設定の理由:
#     学習率 1.25e-5・28k step・ckpt 14k ごと = 今の候補を作った r3t1ms と同じ(r3t1ms は 14k 363 > 28k 352 → 両方を測って良い方を選ぶ)。
#     新しい手本は ×6(boost_select.py): 2,127 本のうち新しい 156 本が学習の約 32%、28k で 1 本あたり約 1 回分(T1 は約 0.8 回分で覚えた)、
#     既に覚えた 1,971 本は残りの 68%(×8 にすると古い分が 6 割を切るので T1 は 6 にした)。
#     判定は memG(T1 400、固定ノイズ)で r3t1ms 14k の 363 と課題ごとの対(oft_gpu/r3t1m_compare.py)。採用なら zip を作り直す(提出はユーザーの了承の後)。
#   名前: r3t1ms2 は 10/31 の不採用の回(2 周目の平滑化)で使ったので r3t1ms3。
#   1) 出発点を HF HF_MODELS_USER の提出用 zip から取り出す(9.1GB、sha256 の頭 73f0344e を確かめる、policy だけ展開)
#   2) launch_r3t1ms.sh(選び出し dgte_t1sm2 → 配合 → ×6 → 学習 → memG)。並走する T2 は r3t2m3(評価サーバ 8471)。
#   ★ GPU: 学習 3 本 + 評価 3 系統は 96GB を超えうる(11/01 夜は学習 2 本 + 評価で 64〜68GB)→ 学習は同時に 2 本まで。T3 を切り分けで止めるか T2 が終わって
#     学習の枠が空いてから起こす。評価サーバは 2 本まで(R3T1MS_PAR)、空きが 22GB 未満なら待つ(launch_r3t1ms.sh の wait_gpu_window)。
#   ★ R3T2M_EVAL_SETS=memG・R3T2M_CKPT=25000: r3t2m3 はこの箱で memG だけ・25k ごと(既定の memE memG/50k のままだと memE の印を待ち続けて評価が始まらない)。
#   ★ 11/02 学習だけ先に: R3T1MS_SETS=none で起こし、学習が終わったら R3T1MS_SETS=memG でもう一度起こす(学習済みなら評価だけ)。
#   usage: setsid nohup bash ~/r3x/launch_r3t1ms3.sh >> ~/data/parc/r3t1ms3.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; DL=/work/dl_t1; BASE_DIR=/work/r3t1ms_c14000
say() { echo "$(date '+%m/%d %H:%M') launch_r3t1ms3: $*"; }
REL=pi/r3/r3t1ms/sub_t1_r3t1msc14000_G.zip; SHA=73f0344e
if [ ! -f "$BASE_DIR/model_weights/policy/model.safetensors" ]; then
  [ -s "$P/.hf_token_models" ] || { say "★ $P/.hf_token_models が無い"; exit 1; }
  mkdir -p "$DL" "$BASE_DIR"
  say "出発点の zip を取る($REL)"
  HF_TOKEN=$(cat "$P/.hf_token_models") "$HOME/venv_parc/bin/python" - "$REL" "$DL" "$BASE_DIR" "$SHA" <<'PY' || { say "★ 出発点を取り出せない"; exit 1; }
import hashlib, os, sys, zipfile
from huggingface_hub import hf_hub_download
rel, dl, base, sha = sys.argv[1:5]
z = hf_hub_download("HF_MODELS_USER/parc2026-models", rel, repo_type="dataset", local_dir=dl, token=os.environ["HF_TOKEN"])
h = hashlib.sha256()
with open(z, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
d = h.hexdigest(); print("  sha256", d[:12])
if not d.startswith(sha):
    raise SystemExit(f"★ sha256 が {sha} で始まらない → 使わない")
with zipfile.ZipFile(z) as zf:
    mem = [m for m in zf.namelist() if "model_weights/policy/" in m]
    if not mem:
        raise SystemExit("★ zip に model_weights/policy が無い")
    for m in mem:
        zf.extract(m, base)
print("  展開", len(mem), "ファイル →", base)
PY
fi
POLICY=$(dirname "$(find "$BASE_DIR" -path '*model_weights/policy/model.safetensors' | head -1)")
[ -f "$POLICY/model.safetensors" ] || { say "★ 出発点の policy が見つからない($BASE_DIR)"; exit 1; }
say "出発点 $POLICY"
export TAG=r3t1ms3 R3T1MS_BASE="$POLICY" R3T1MS_LR=1.25e-5 R3T1MS_STEPS=28000 R3T1MS_CKPT=14000 R3T1MS_SRC=dgte_t1sm2 R3T1MS_BOOST=6 \
       R3T1MS_SKIP=_smooth_src,evr1gv_i0,dagt1_roll,dagt2_roll,dgte_t1sm,dgte_t1sel,dgte_t2sm,dgte_t2sel,dgte_t2sm2 \
       R3T1MS_PREFER=ppds32_i0,ppds33_i0,ppds34_i0,ppds23_i0,ppds24_i0,ppds25_i0,ppds20_i0,ppds21_i0,ppds22_i0,dagt1_fill_rest,dagt1_fill_pri,dagt1_fill_memG,ppds8_i0,ppds9_i0,ppds10_i0 \
       R3T1MS_T2TAG=r3t2m3 R3T2M_EVAL_SETS=memG R3T2M_CKPT=25000 R3T1MS_BUSY_PORTS=8471 R3T1MS_PAR=${R3T1MS_PAR:-2} R3T1MS_NEED="$P/after_t1rest.log:AFTER_T1REST_DONE"
exec bash ~/r3x/launch_r3t1ms.sh
