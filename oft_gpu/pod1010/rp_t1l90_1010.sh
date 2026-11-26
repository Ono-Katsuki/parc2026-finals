#!/bin/bash
# 10/10 T1 の LIBERO-90 レッグ r2l90t1 のやり直し(10/10 01:07 の Pod 再起動で 6,740 step で止まった。ユーザー追加予算)。
#   何度走らせても同じ所に戻る形(supervise_1010.sh が再起動のたびに起こす): 学習は手元か HF の最新 ckpt(optimizer 込み)から --resume、
#   評価は t12 の DONE で済みを飛ばす。配合・設定は rp_l90_1009.sh と同じ(data_r2l90t1、GROUPS {l90:1, own:2}、lr 5e-5、batch 4×16)。
#   評価は R1 と 18k だけ(9k は省く、時間と費用)。物差し l90bT1(31×4、tc_l90.json)と t1r(90×4)。
set -uo pipefail
W=/workspace/w; KIT=$W/kit; LP=$W/LIBERO-plus; TOK=/workspace/tok; VENDOR=$KIT/finals_sub/vendor; P=$W/parc
PYT=$W/venv/bin/python; LEG=r2l90t1; RUN=$W/runs/${LEG}_s0; STEPS=18000; SAVE=4500
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf HOME=${HOME:-/root} HF_HUB_ENABLE_HF_TRANSFER=0
log() { echo "$(date '+%m/%d %H:%M') $*"; }
[ -f "$W/T1_DONE" ] && { log "T1 は済み"; exit 0; }

log "a) 準備(apt・EGL・LIBERO の設定・venv。rp_eval_1009.sh の前半を借りる)"
n=$(grep -n '^log "e4)' "$KIT/oft_gpu/pod1009/rp_eval_1009.sh" | cut -d: -f1)
head -n $((n - 1)) "$KIT/oft_gpu/pod1009/rp_eval_1009.sh" > "$W/eval_funcs.sh"
sed -i 's#PARC_TC="$KIT/work/evalcfg/tc.json"#PARC_TC="${T12_TC:-$KIT/work/evalcfg/tc.json}"#' "$W/eval_funcs.sh"
grep -q 'T12_TC' "$W/eval_funcs.sh" || { log "★ t12 の tc 差し替えに失敗"; exit 1; }
source "$W/eval_funcs.sh"
for _d in "bddl_files/libero_90x:bddl_files/libero_90x" "init_files/libero_90x:init_files/libero_90x" "init_files_newobj/libero_90x:init_files/libero_newobj/libero_90x"; do
  mkdir -p "$LP/libero/libero/${_d#*:}" && cp -R "$KIT/work/l90x_assets/${_d%%:*}/." "$LP/libero/libero/${_d#*:}/"
done

if [ ! -s "$RUN/ckpt_$STEPS/adapter_model.safetensors" ]; then
  # ★ 途中の ckpt(4.5k)には AdamW が入っていない(--save-opt は最終版だけ)→ 10/10 は最初からやり直し、PARC_RESUME_DIR に 1,000 step ごとの再開点を置く
  RES=$W/resume_l90; res=""; best=0
  if [ -s "$RES/trainer_state.json" ] && [ -s "$RES/optimizer.pt" ]; then res=$RES; best=$(python3 -c "import json;print(json.load(open('$RES/trainer_state.json'))['step'])" 2>/dev/null || echo "?"); fi
  [ -n "$res" ] || { rm -rf "$RUN"; mkdir -p "$RUN"; : > "$W/logs/train_$LEG.log"; }
  log "c) 学習 $LEG を ${res:+$best から}$STEPS へ(${res:-最初から})"
  export HF_MODELS=katsukiono/parc2026-box HF_MODELS_TOKEN=$(cat "$TOK/main")
  PARC_OFT_MODEL="$W/oft_model" PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CHUNK_STRIDE=1 PYTHONPATH="$KIT/oft" \
    PARC_CKPT_HOOK="$KIT/oft_gpu/ckpt_push.sh" PARC_CKPT_KEEP="9000" PARC_P="$P" PYBOOT="$PYT" PARC_RESUME_DIR="$RES" PARC_RESUME_EVERY=1024 \
    "$PYT" "$KIT/oft/train_oft_sft.py" --save-opt --model "$W/model_r1base" --vendor "$VENDOR" --data "$W/data_$LEG" --loader "$KIT/work" \
      --meta "$W/task_meta_$LEG.json" --out "$RUN" --steps "$STEPS" --save-every "$SAVE" \
      --batch 4 --accum 16 --lr 5e-5 --seed 0 ${res:+--resume "$res"} >> "$W/logs/train_$LEG.log" 2>&1
  rc=$?; log "学習の終わり rc=$rc"; grep -E "resume|再開|★" "$W/logs/train_$LEG.log" | tail -4
  [ -s "$RUN/ckpt_$STEPS/adapter_model.safetensors" ] || { log "★ 最終 ckpt が無い"; exit 1; }
  HF_TOKEN=$(cat "$TOK/main") /workspace/vb/bin/python - "$RUN/ckpt_$STEPS" <<'PY' || log "★ 最終 ckpt の退避失敗(手元に残す)"
import os, sys
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path=sys.argv[1], path_in_repo="adapters/r2l90t1_s0/ckpt_18000",
    repo_id="katsukiono/parc2026-box", repo_type="dataset", commit_message="pod 10/10 r2l90t1 18k")
print("  最終 ckpt を HF へ", flush=True)
PY
fi
rm -f "$W/L90_PLAN"

log "d) 焼く 18k → 評価 R1 / 18k(l90bT1 → t1r)"
m=$W/model_l90_18000
if [ ! -f "$m/.complete" ]; then
  ad=$RUN/ckpt_$STEPS
  for _f in "$ad"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
  rm -rf "$m"; "$PYT" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/model_r1base" --a "$ad" --b "$ad" --vendor "$VENDOR" --out "$m" > "$W/logs/bake_l90_18000.log" 2>&1 \
    && touch "$m/.complete" || { log "★ 焼き失敗"; exit 1; }
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); par=$(( (free - 4000) / 17000 )); [ $par -gt 4 ] && par=4; [ $par -lt 1 ] && par=1
log "  並列 $par"
for ruler in l90bT1 t1r; do
  tf=$([ $ruler = t1r ] && echo t1_ruler_tasks.txt || echo l90bT1_tasks.txt); tc=$([ $ruler = t1r ] && echo tc.json || echo tc_l90.json)
  T12_TC=$KIT/work/evalcfg/$tc t12 r1_$ruler "$W/model_r1base" $tf $par
  T12_TC=$KIT/work/evalcfg/$tc t12 l90_18000_$ruler "$m" $tf $par
done
touch "$W/T1_DONE"; log "T1_DONE"
