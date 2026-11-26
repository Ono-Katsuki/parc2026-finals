#!/bin/bash
# ★ 10/07 ユーザーの指示→ T3 レッグ(r2t3x)は R3 でデータ(新しい組み合わせの手本)を揃えてから。
#   空いた GPU 枠で r2tsel2 と r2tmargin を両方とも 9k の続きから 18k まで伸ばし(最終 ckpt の AdamW から --resume、LR 定数・同じ配合・seed)、
#   それぞれ box で t2・t2colB を測る(R1・r2tsel 18k/9k・2 本の 9k と同じ機械で並べる)。
#   順番: r2tsel2 → r2tmargin。1 本終わるごとに ckpt_18000 を HF へ上げ、評価キューに「ckpt:<leg>:18000」の t2・t2colB を足して評価レーンを起こす
#   (元の評価レーンは 9k の評価を終えると抜けるので、box_chain の評価レーンを新しく起動する。走っていれば足すだけ)。2,250 step ごとに HF へ。
#   使い方(box): setsid nohup bash ~/launch_ext18k_both.sh >> ~/data/parc/ext18k_launch.log 2>&1 < /dev/null &
set -u
P=$HOME/data/parc; KIT=/work/kit; ST=$P/stamps; Q=$P/eval_queue.txt
say() { echo "$(date '+%m/%d %H:%M') [ext18k] $*"; }
has_cmd() { local pat=$1 p a; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *$pat*) return 0;; esac; done; return 1; }
say "r2tmargin の学習済み・学習レーンの終わりを待つ"
until [ -f "$ST/s20_r2tmargin_0" ] && [ -s "$P/adapters/r2tmargin_s0/adapter_model.safetensors" ] && ! has_cmd "train_oft_sft.py"; do sleep 60; done
export HF_MODELS=HF_MODELS_USER/parc2026-models PARC_P=$P PYBOOT=$(command -v python3)
export HF_MODELS_TOKEN=$(cat $P/.hf_token_models)
ENVS="PYTHONPATH=$KIT/oft PARC_OFT_MODEL=/work/oft_model PARC_CHUNK_STRIDE=8 PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CKPT_HOOK=$KIT/oft_gpu/ckpt_push.sh PARC_CKPT_KEEP=18000 ROOT=/work"
for LEG in r2tsel2 r2tmargin; do
  AD=$P/adapters/${LEG}_s0; D=/work/data_$LEG; OUT=/work/runs/${LEG}_s0
  for f in "$AD/optimizer.pt" "$AD/trainer_state.json" "$AD/adapter_model.safetensors" "$D/GROUPS.json" "/work/task_meta_$LEG.json" /work/model_r1base/.complete; do
    [ -e "$f" ] || { say "★ $LEG: $f が無い → この本は飛ばす"; continue 2; }
  done
  until ! has_cmd "train_oft_sft.py"; do sleep 60; done
  ARGS="--save-opt --model /work/model_r1base --vendor $KIT/finals_sub/vendor --data $D --loader $KIT/work --meta /work/task_meta_$LEG.json --out $OUT --steps 18000 --save-every 2250 --batch 4 --accum 16 --lr 5e-5 --seed 0"
  cd /work && env $ENVS $HOME/venv_parc/bin/python $KIT/oft/train_oft_sft.py $ARGS --resume "$AD" --resume-check >> $P/train_${LEG}_ext.log 2>&1 \
    || { say "★ $LEG: --resume-check に失敗 → 飛ばす"; continue; }
  say "$LEG: $(grep -a 'resume-check OK' $P/train_${LEG}_ext.log | tail -1)"
  say "$LEG を 9k → 18k(2,250 step ごとに保存)"
  cd /work && env $ENVS $HOME/venv_parc/bin/python $KIT/oft/train_oft_sft.py $ARGS --resume "$AD" >> $P/train_${LEG}_ext.log 2>&1
  say "$LEG: 学習の終わり rc=$?"
  [ -d "$OUT/ckpt_18000" ] || { say "★ $LEG: ckpt_18000 が無い(途中の ckpt は HF にある)"; continue; }
  mkdir -p /work/ext_opt/$LEG && mv "$OUT/ckpt_18000/optimizer.pt" /work/ext_opt/$LEG/ 2>/dev/null
  if bash $KIT/oft_gpu/ckpt_push.sh "$OUT/ckpt_18000" 18000 99999; then
    say "$LEG: ckpt_18000 を HF へ(adapters/${LEG}_s0/ckpt_18000)"
    for l in "${LEG}18k_t2 ckpt:${LEG}:18000 t2_tasks.txt 40" "${LEG}18k_t2colB ckpt:${LEG}:18000 t2colB_tasks.txt 70"; do grep -qxF "$l" "$Q" 2>/dev/null || echo "$l" >> "$Q"; done
    if has_cmd "box_chain.sh"; then say "$LEG: 評価レーンが動いている → キューに足しただけ"
    else
      setsid nohup bash -c "cd /work && LANE=eval LEGS=\"r2tsel2 r2tmargin\" R2_TIER1_SKIP=\"r2tsel2 r2tmargin\" R2_FINAL_RULERS=\"t2 t2colB\" RUN_AB=0 EVAL_PAR=2 EVAL_PAR_IDLE=4 bash $KIT/oft_gpu/box_chain.sh" >> $P/chain_eval.log 2>&1 < /dev/null &
      say "$LEG: 評価レーンを起動(キューの t2・t2colB)"
    fi
  else say "★ $LEG: HF への写しに失敗 → 評価キューには足さない"; fi
done
flock /work/.push.lock parc-home-sync data-push >> $HOME/push_ext.log 2>&1; say "data-push rc=$?"
say "EXT_BOTH_DONE"
