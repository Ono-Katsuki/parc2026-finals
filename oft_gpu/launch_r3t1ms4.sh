#!/bin/bash
# ★ 11/02 T1 の r3t1ms4 = r3t1ms 14k(memG 363、提出用 zip sha 73f0344e)から、ラメキンの手本 69 本だけを ×3 で続ける(ユーザーの指示)。
#   r3t1ms3(新しい手本 156 本 ×6 = 学習の 32%)は 345 で不採用 → 原因は (1) 解けていた課題(居間 6・椀を皿に・モカ・引き出し)への「直し」の手本の食い違い
#   (2) 重くした分で元の手本の見直しが減り最長の電子レンジ(変種 9)を忘れた。今回は直し(ppds20〜34・DAgger の直し)と不採用の 2 周目の平滑化(ppds14〜16)を
#   選び出しから外し(選び出し dgte_t1sm4 = r3t1ms3 の 2,127 課題から直し 100 本を 1 周目の平滑化などに戻したもの + ラメキン ppds35 69)、ラメキンだけ ×3(学習の約 9%)。
#   学習率 1.25e-5(r3t1ms と同じ)・14k step・ckpt 7k ごと。判定は memG で r3t1ms 14k の 363 と課題ごとの対(採用 = 得 − 失 ≥ 3・r3t1ms 側に有意でない・jerk の悪化 5% 以内)。
#   学習だけ(R3T1MS_SETS=none)、評価は ruler_eval.sh memG を手で。記録 records/2026-10-30/r3x.md。
#   usage: setsid nohup bash ~/r3x/launch_r3t1ms4.sh >> ~/data/parc/r3t1ms4.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; DL=/work/dl_t1; BASE_DIR=/work/r3t1ms_c14000
say() { echo "$(date '+%m/%d %H:%M') launch_r3t1ms4: $*"; }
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
export TAG=r3t1ms4 R3T1MS_BASE="$POLICY" R3T1MS_LR=1.25e-5 R3T1MS_STEPS=14000 R3T1MS_CKPT=7000 R3T1MS_SRC=dgte_t1sm4 R3T1MS_BOOST=3 R3T1MS_SETS=none \
       R3T1MS_SKIP=_smooth_src,evr1gv_i0,evr1gv2_i0,dgte_t1sm2,dgte_t2sm2,dgte_t1sm4,dgte_t1m200,dagt1_fill_memG,dagt1_fill_pri,dagt1_fill_rest,dagt1_roll,dagt1_tchr,dagt1_tchr_dag_t1_roll_pri,dagt1_tchr_dag_t1_roll_rest,dagt2_fill_memE,dagt2_fill_memG,dagt2_roll,dagt2_tchr_memE,dagt2_tchr_memG,dagt2_tchr_roll,h3_r3pac60000_r0,h3_r3pac60000_r1,ppds14_i0,ppds15_i0,ppds16_i0,ppds17_i0,ppds18_i0,ppds19_i0,ppds20_i0,ppds21_i0,ppds22_i0,ppds23_i0,ppds24_i0,ppds25_i0,ppds26_i0,ppds27_i0,ppds28_i0,ppds29_i0,ppds30_i0,ppds31_i0,ppds32_i0,ppds33_i0,ppds34_i0,ppds37_i0,ppds38_i0,ppds39_i0,ppds40_i0,ppds41_i0,ppds42_i0,ppds43_i0,ppds44_i0,ppds45_i0,ppds46_i0 \
       R3T1MS_PREFER=ppds35_i0,ppds36_i0,ramekin_i0,ppds8_i0,ppds9_i0,ppds10_i0 \
       R3T1MS_T2TAG=r3t2m3 R3T2M_EVAL_SETS=memG R3T2M_CKPT=20000 R3T1MS_BUSY_PORTS=8471 R3T1MS_PAR=1 R3T1MS_NEED="$P/after_t1rest.log:AFTER_T1REST_DONE"
exec bash ~/r3x/launch_r3t1ms.sh
