#!/bin/bash
# 10/10 T3 の追加学習 r2t3ft(ユーザーの指示→ 分析で 63k 以降は学習データへの合わせすぎ → 新しい種の手本で揺らす)。
#   出発点 = R1 + r2t3f 63k を焼いたモデル(63k の途中 ckpt には AdamW が無いので、その上に新しい LoRA)。
#   配合 = r2t3f と同じ 4 群(data_r2t3f、stride は元の k 倍に間引く)+ 新しい手本 s3(pool_t3s3、t3s2 と同じ作り方・新しい種)を約 35%。
#   lr 5e-5・9k step・4.5k ごと(どちらも手元に残す)。PARC_RESUME_DIR で再起動から続ける。評価は cond3 × 3(PAR 2 = 63k の 50/120 と同じ分け方)。
#   supervise_1010.sh が T1_DONE の後に起こす。T3DATA_DONE(データレーン)を待つ。
set -uo pipefail
W=/workspace/w; KIT=$W/kit; LP=$W/LIBERO-plus; TOK=/workspace/tok; VENDOR=$KIT/finals_sub/vendor; P=$W/parc
VE=$W/venv_eval; PY=$VE/bin/python; PYT=$W/venv/bin/python; T=$W/t3eval; EP=3; LEG=r2t3ft; RUN=$W/runs/${LEG}_s0; D=$W/data_$LEG
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf HOME=${HOME:-/root} HF_HUB_ENABLE_HF_TRANSFER=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PARC_LIBERO=$LP PARC_FIN=$HOME/dev/PARC2026_final
log() { echo "$(date '+%m/%d %H:%M') $*"; }
[ -f "$W/T3_DONE" ] && exit 0
until [ -f "$W/T3DATA_DONE" ]; do sleep 60; done
dl() { HF_TOKEN=$(cat "$TOK/main") /workspace/vb/bin/python - "$@"; }
mkdir -p "$T/res" "$W/logs"
srvdir() {  # srvdir <モデル dir> → $T/srv(採点と同じ配置: policy_server.py / vendor / model_weights/{policy, 頭部, hf_cache})
  local s=$T/srv m=$1
  rm -rf "$s"; mkdir -p "$s/model_weights"
  cp "$T/pack/srv/policy_server.py" "$s/"; ln -s "$VENDOR" "$s/vendor"; cp -r "$T/pack/srv/hf_cache" "$s/model_weights/hf_cache"
  ln -s "$m" "$s/model_weights/policy"
  for h in action_head--150000_checkpoint.pt proprio_projector--150000_checkpoint.pt; do ln -s "$m/$h" "$s/model_weights/$h"; done
}
measure() {  # measure <名前> <焼き済みモデル dir>  PAR は 2 に固定(63k の 50/120 と同じ分け方 = cond の乱数列が同じ → 対応で比べられる)
  local name=$1_cond3x$EP m=$2 k PAR=2
  [ -f "$T/res/DONE_$1" ] && { log "  $1 は済み"; return 0; }
  srvdir "$m"
  rm -rf "$T/shard"; mkdir -p "$T/shard"
  local i=0; for b in "$KIT/work/t3_cond3"/*.bddl; do k=$((i % PAR)); mkdir -p "$T/shard/$k"; ln -s "$(readlink -f "$b")" "$T/shard/$k/"; i=$((i + 1)); done
  local SRVS=() CP=()
  for k in $(seq 0 $((PAR - 1))); do "$PY" "$T/srv/policy_server.py" --port $((8300 + k)) > "$W/logs/srv_t3_$1_$k.log" 2>&1 & SRVS[$k]=$!; done
  for k in $(seq 0 $((PAR - 1))); do
    for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((8300 + k))/" && break; kill -0 ${SRVS[$k]} 2>/dev/null || { log "★ server 落ち"; kill "${SRVS[@]}" 2>/dev/null; return 1; }; sleep 5; done
  done
  log "  評価 $name"
  for k in $(seq 0 $((PAR - 1))); do
    (cd "$KIT" && PYTHONPATH="$LP" "$PY" work/eval_t3_policy.py --bddl-dir "$T/shard/$k" --meta work/t3_train/BENCH.json \
      --server-url "http://127.0.0.1:$((8300 + k))" --episodes "$EP" --max-steps 300 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init \
      --limit 0 --out "$T/res/${name}_$k.json" > "$W/logs/eval_t3_$1_$k.log" 2>&1) & CP[$k]=$!
  done
  wait "${CP[@]}"; kill "${SRVS[@]}" 2>/dev/null; wait "${SRVS[@]}" 2>/dev/null
  "$PY" - "$T/res" "$name" <<'PYS' | tee "$T/res/SUMMARY_$name.txt"
import sys, json, glob
rows = [r for f in glob.glob(f"{sys.argv[1]}/{sys.argv[2]}_*.json") for r in json.load(open(f))]
ok = sum(r["done"] and not r["collided"] for r in rows); lift = sum(r.get("obj_lift_max", 0) > 0.03 for r in rows)
gt = sum((not (r["done"] and not r["collided"])) and r.get("obj_lift_max", 0) > 0.03 and r["steps"] >= 300 for r in rows)
print(f"  {sys.argv[2]}: 成功 {ok}/{len(rows)}・掴み {lift}・掴んだまま時間切れ {gt}")
PYS
  [ "$(cat "$T"/res/"${name}"_*.json 2>/dev/null | wc -c)" -gt 100 ] && touch "$T/res/DONE_$1"
  HF_TOKEN=$(cat "$TOK/main") /workspace/vb/bin/python -c "
import os; from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_folder(folder_path='/workspace/w/t3eval/res', path_in_repo='results/pod1009/t3', repo_id='katsukiono/parc2026-box', repo_type='dataset', commit_message='pod 10/10 t3ft eval')" || true
}

log "a) R1 + 63k を焼く(新しい LoRA の土台)"
B=$W/model_t3_63k
if [ ! -f "$B/.complete" ]; then
  rm -rf "$W/ad63"; HF_TOKEN=$(cat "$TOK/main") /workspace/vb/bin/python -c "
import os; from huggingface_hub import snapshot_download
snapshot_download('katsukiono/parc2026-box', repo_type='dataset', token=os.environ['HF_TOKEN'], allow_patterns=['adapters/r2t3f_s0/ckpt_63000/*'], ignore_patterns=['*optimizer.pt'], local_dir='/workspace/w/ad63dl')" || exit 1
  mv "$W/ad63dl/adapters/r2t3f_s0/ckpt_63000" "$W/ad63"; rm -rf "$W/ad63dl"
  for _f in "$W/ad63"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
  rm -rf "$B"; "$PYT" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/model_r1base" --a "$W/ad63" --b "$W/ad63" --vendor "$VENDOR" --out "$B" > "$W/logs/bake_t3_63k.log" 2>&1 && touch "$B/.complete" || { log "★ 焼き失敗"; exit 1; }
fi

log "b) 配合"
if [ ! -s "$D/GROUPS.json" ]; then
  rm -rf "$D"; mkdir -p "$D/s3"
  for g in t3dom t3base t3lang fwd; do cp -a "$W/data_r2t3f/$g" "$D/$g"; done
  # ★ 品質の門(データは妥協しない): t3s2 と同じ点検(長さ・枚数・グリッパ・|z|・飽和・jerk・真っ黒/同一画像・取り違え・重複)。引っかかったものは外す
  mkdir -p "$W/t3d/work/audit"; cp "$KIT/work/audit/quality_1007.py" "$W/t3d/work/audit/"
  [ -e "$W/t3d/work/pool_t3s2" ] || ln -s "$W/t3pools/pool_t3s2" "$W/t3d/work/pool_t3s2"   # 比べる基準(r2t3f で使った同じ作り方の手本)
  (cd "$W/t3d" && "$PY" work/audit/quality_1007.py t3s2 > "$W/logs/quality_t3s2.log" 2>&1; Q_BAD_JSON="$W/q_t3s3_bad.json" "$PY" work/audit/quality_1007.py t3s3 > "$W/logs/quality_t3s3.log" 2>&1) || { log "★ 品質点検が落ちた"; exit 1; }
  grep -vE "Gym|gymnasium|migration|robosuite" "$W/logs/quality_t3s2.log" | tail -12
  cat "$W/logs/quality_t3s3.log" | grep -vE "Gym|gymnasium|migration" | tail -25
  "$PYT" -c "import json; b=json.load(open('$W/q_t3s3_bad.json')); print('\n'.join(sorted({__import__('os').path.basename(f) for v in b.values() for f in v for f in [f.split()[0]]})))" > "$W/q_t3s3_bad.txt" 2>/dev/null || : > "$W/q_t3s3_bad.txt"
  nb=0; for f in "$W"/t3d/work/pool_t3s3/*.npz; do grep -qxF "$(basename "$f")" "$W/q_t3s3_bad.txt" && { nb=$((nb + 1)); continue; }; ln -s "$f" "$D/s3/pool_t3s3__$(basename "$f")"; done
  log "  品質で外した $nb 本 / 使う $(ls "$D/s3" | wc -l) 本"
  "$PYT" - "$D" "$W/data_r2t3f/GROUPS.json" <<'PYG' || { log "★ 配合失敗"; exit 1; }
import json, sys, glob, zipfile, math, numpy as np
d, g0 = sys.argv[1], json.load(open(sys.argv[2]))
def frames(k):
    s = 0
    for f in glob.glob(f"{d}/{k}/*.npz"):
        with zipfile.ZipFile(f) as z: m = json.loads(str(np.load(z.open("meta.npy"), allow_pickle=True)))
        s += sum(int(e.get("steps", 0)) for e in m["episodes"] if e.get("success", True))
    return s
fr = {k: frames(k) for k in list(g0) + ["s3"]}
old = sum(fr[k] / g0[k] for k in g0); new = fr["s3"]
kx = max(1, math.ceil(old * 0.35 / (0.65 * new))) if new else 1   # 新しい手本が約 35% になるように元の群を k 倍に間引く
g = {k: g0[k] * kx for k in g0}; g["s3"] = 1
json.dump(g, open(f"{d}/GROUPS.json", "w"))
tot = sum(fr[k] / g[k] for k in g)
print("  " + "・".join(f"{k} {fr[k] // g[k]:,}({fr[k] / g[k] / tot:.0%})" for k in g) + f" / GROUPS {g}", flush=True)
PYG
  echo "{}" > "$W/task_meta_$LEG.json"
fi
log "  GROUPS $(cat "$D/GROUPS.json")"

if [ ! -s "$RUN/ckpt_9000/adapter_model.safetensors" ]; then
  RES=$W/resume_t3ft; res=""
  [ -s "$RES/trainer_state.json" ] && [ -s "$RES/optimizer.pt" ] && res=$RES
  [ -n "$res" ] || { rm -rf "$RUN"; mkdir -p "$RUN"; }
  log "c) 学習 $LEG(63k の上に新しい LoRA、9k、${res:+再開 }lr 5e-5)"
  export HF_MODELS=katsukiono/parc2026-box HF_MODELS_TOKEN=$(cat "$TOK/main")
  PARC_OFT_MODEL="$W/oft_model" PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CHUNK_STRIDE=1 PYTHONPATH="$KIT/oft" \
    PARC_CKPT_HOOK="$KIT/oft_gpu/ckpt_push.sh" PARC_CKPT_KEEP="4500" PARC_P="$P" PYBOOT="$PYT" PARC_RESUME_DIR="$RES" PARC_RESUME_EVERY=1024 \
    "$PYT" "$KIT/oft/train_oft_sft.py" --save-opt --model "$B" --vendor "$VENDOR" --data "$D" --loader "$KIT/work" \
      --meta "$W/task_meta_$LEG.json" --out "$RUN" --steps 9000 --save-every 4500 \
      --batch 4 --accum 16 --lr 5e-5 --seed 0 ${res:+--resume "$res"} >> "$W/logs/train_$LEG.log" 2>&1
  log "学習の終わり rc=$?"; [ -s "$RUN/ckpt_9000/adapter_model.safetensors" ] || { log "★ 最終 ckpt が無い"; exit 1; }
  HF_TOKEN=$(cat "$TOK/main") /workspace/vb/bin/python -c "
import os; from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_folder(folder_path='$RUN/ckpt_9000', path_in_repo='adapters/r2t3ft_s0/ckpt_9000', repo_id='katsukiono/parc2026-box', repo_type='dataset', commit_message='pod 10/10 r2t3ft 9k')" || log "★ 9k の退避失敗"
fi

log "d) 評価(9k → 4.5k、cond3 × 3、PAR 2)"
for c in 9000 4500; do
  m=$W/model_t3ft_$c; ad=$RUN/ckpt_$c
  [ -f "$T/res/DONE_r2t3ft$c" ] && continue
  [ -s "$ad/adapter_model.safetensors" ] || { log "★ ckpt_$c が手元に無い"; continue; }
  for _f in "$ad"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
  if [ ! -f "$m/.complete" ]; then rm -rf "$m"; "$PYT" "$KIT/oft_gpu/soup_from_adapters.py" --base "$B" --a "$ad" --b "$ad" --vendor "$VENDOR" --out "$m" > "$W/logs/bake_t3ft_$c.log" 2>&1 && touch "$m/.complete" || { log "★ 焼き失敗 $c"; continue; }; fi
  measure r2t3ft$c "$m"; rm -rf "$m"
done
touch "$W/T3_DONE"; log "T3_DONE"
