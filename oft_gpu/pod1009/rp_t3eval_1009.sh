#!/bin/bash
# 10/09 夕 評価レーンの 3 本目: T3 r2t3f の ckpt を cond3 で 1 課題 3 回(ユーザーの指示)。
#   Mac(eval_r2t3f_mac.sh)は 1 課題 1 回で、18k 9/40 と 27k 8/40 は課題単位で 5 得 6 失 = 区別できない。提出 ckpt を選ぶには回数が要る。
#   rp_eval2_1009.sh が EVAL2_DONE を出してから走る。ckpt は 18k(学習レーンの再開点 res_r2t3f)と katsukiono adapters/r2t3f_s0/ckpt_N。
#   新しい順でなく、まだ測っていない最小の step から順に(曲線を作る)。90000 を測ったら終わり。
#   サーバは採点と同じ msgpack の policy_server.py(Mac の work/f5rep27000_srv と同じもの)、評価は work/eval_t3_policy.py --cond-hard。
#   必要なファイルは t3pack.tar(Mac から送る): eval/teacher の py・t3_train の bddl/BENCH・t3_cond3(_init)・PARC2026_final の compe/pipeline・hf_cache。
#     setsid nohup bash /workspace/w/kit/oft_gpu/pod1009/rp_t3eval_1009.sh > /workspace/w/run_t3eval.log 2>&1 < /dev/null &
set -uo pipefail
W=/workspace/w; KIT=$W/kit; LP=$W/LIBERO-plus; VB=/workspace/vb; TOK=/workspace/tok; VENDOR=$KIT/finals_sub/vendor
VE=$W/venv_eval; PY=$VE/bin/python; PYT=$W/venv/bin/python; T=$W/t3eval; EP=${T3_EPISODES:-3}
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf HOME=${HOME:-/root} HF_HUB_ENABLE_HF_TRANSFER=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PARC_LIBERO=$LP
log() { echo "$(date '+%m/%d %H:%M') $*"; }
dl() { HF_TOKEN=$(cat "$TOK/main") "$VB/bin/python" - "$@"; }
mkdir -p "$T/res" "$W/logs"

log "t0) 道具を展開(t3pack.tar)"
[ -f "$W/t3pack.tar" ] || { log "★ t3pack.tar が無い"; exit 1; }
mkdir -p "$T/pack" && tar xf "$W/t3pack.tar" -C "$T/pack" || exit 1
cp -rn "$T/pack/kit/." "$KIT/"
mkdir -p "$HOME/dev/PARC2026_final" && cp -r "$T/pack/fin/." "$HOME/dev/PARC2026_final/"
export PARC_FIN=$HOME/dev/PARC2026_final
[ -f "$HOME/.libero/config.yaml" ] || { log "★ ~/.libero/config.yaml が無い"; exit 1; }
ls "$KIT/work/t3_cond3"/*.bddl | wc -l | xargs -I{} echo "  cond3 bddl {} 本(40 を期待)"

log "t1) 前の評価(rp_eval2_1009.sh)の終わりを待つ"
until grep -q EVAL2_DONE "$W/run_eval2.log" 2>/dev/null; do sleep 60; done

steps() {  # まだ測っていない step(18000 + HF の ckpt)を小さい順に
  dl "$T/res" <<'PY'
import os, sys
from huggingface_hub import HfApi
a = HfApi(token=os.environ["HF_TOKEN"]); st = {18000}
try:
    for f in a.list_repo_tree("katsukiono/parc2026-box", path_in_repo="adapters/r2t3f_s0", repo_type="dataset"):
        if "/ckpt_" in f.path:
            s = int(f.path.rsplit("_", 1)[1])
            names = {g.path.rsplit("/", 1)[1] for g in a.list_repo_tree("katsukiono/parc2026-box", path_in_repo=f.path, repo_type="dataset")}
            if "adapter_model.safetensors" in names and "action_head__150000_checkpoint.pt" in names | {n.replace("--", "__") for n in names}:
                st.add(s)
except Exception as e:
    print(f"# list 失敗 {e}", file=sys.stderr)
done = {int(p.split("_")[1]) for p in os.listdir(sys.argv[1]) if p.startswith("DONE_")}
print(" ".join(str(s) for s in sorted(st - done)))
PY
}
getad() {  # getad <step> → $T/ad_<step>
  local d=$T/ad_$1
  [ "$1" = 18000 ] && { echo "$W/res_r2t3f"; return 0; }
  if [ ! -s "$d/adapter_model.safetensors" ]; then
    dl "$1" <<'PY' >&2 || return 1
import os, sys
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[f"adapters/r2t3f_s0/ckpt_{sys.argv[1]}/*"],
                  ignore_patterns=["*optimizer.pt"], local_dir="/workspace/w/t3eval/dl")
PY
    rm -rf "$d"; mv "$T/dl/adapters/r2t3f_s0/ckpt_$1" "$d"; rm -rf "$T/dl"
    for _f in "$d"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
  fi
  [ -s "$d/adapter_model.safetensors" ] && echo "$d"
}
srvdir() {  # srvdir <モデル dir> → $T/srv(採点と同じ配置: policy_server.py / vendor / model_weights/{policy, 頭部, hf_cache})
  local s=$T/srv m=$1
  rm -rf "$s"; mkdir -p "$s/model_weights"
  cp "$T/pack/srv/policy_server.py" "$s/"; ln -s "$VENDOR" "$s/vendor"; cp -r "$T/pack/srv/hf_cache" "$s/model_weights/hf_cache"
  ln -s "$m" "$s/model_weights/policy"
  for h in action_head--150000_checkpoint.pt proprio_projector--150000_checkpoint.pt; do ln -s "$m/$h" "$s/model_weights/$h"; done
}
measure() {  # measure <step>
  local n=$1 ad m=$T/model_cur name=r2t3f$1_cond3x$EP k
  ad=$(getad "$n") || { log "★ ckpt_$n の取得失敗"; return 1; }
  rm -rf "$m"; log "  焼く ckpt_$n(空き $(df -BG /workspace | awk 'NR==2{print $4}'))"
  "$PYT" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/model_r1base" --a "$ad" --b "$ad" --vendor "$VENDOR" --out "$m" > "$W/logs/bake_t3_$n.log" 2>&1 \
    || { log "★ 焼き失敗"; tail -3 "$W/logs/bake_t3_$n.log"; return 1; }
  srvdir "$m"
  # 並列数 = GPU の空き ÷ 1 本 17GB(policy_server は 1 本 1 クライアントの状態持ち)。学習中は 2、学習が終われば 5〜6(10/09 ユーザーの指示)
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  PAR=$(( (free - 4000) / 17000 )); [ $PAR -gt 6 ] && PAR=6; [ $PAR -lt 1 ] && PAR=1
  [ -f "$W/L90_PLAN" ] && [ $PAR -gt 2 ] && PAR=2   # LIBERO-90 のレッグ(rp_l90_1009.sh)が学習を待っている/学習中は空けておく
  log "  GPU 空き ${free}MiB → 並列 $PAR"
  rm -rf "$T/shard"; mkdir -p "$T/shard"
  local i=0; for b in "$KIT/work/t3_cond3"/*.bddl; do k=$((i % PAR)); mkdir -p "$T/shard/$k"; ln -s "$(readlink -f "$b")" "$T/shard/$k/"; i=$((i + 1)); done
  local SRVS=() CP=()
  for k in $(seq 0 $((PAR - 1))); do
    "$PY" "$T/srv/policy_server.py" --port $((8300 + k)) > "$W/logs/srv_t3_${n}_$k.log" 2>&1 & SRVS[$k]=$!
  done
  for k in $(seq 0 $((PAR - 1))); do
    for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((8300 + k))/" && break; kill -0 ${SRVS[$k]} 2>/dev/null || { log "★ server 落ち"; tail -5 "$W/logs/srv_t3_${n}_$k.log"; kill "${SRVS[@]}" 2>/dev/null; return 1; }; sleep 5; done
    grep -qi "could not load\|missing keys" "$W/logs/srv_t3_${n}_$k.log" && log "★ 重みの読み込みに警告(srv_t3_${n}_$k.log)"
  done
  log "  評価 $name: 40 課題 × $EP 回、$PAR 本"
  for k in $(seq 0 $((PAR - 1))); do
    (cd "$KIT" && PYTHONPATH="$LP" "$PY" work/eval_t3_policy.py --bddl-dir "$T/shard/$k" --meta work/t3_train/BENCH.json \
      --server-url "http://127.0.0.1:$((8300 + k))" --episodes "$EP" --max-steps 300 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init \
      --limit 0 --out "$T/res/${name}_$k.json" > "$W/logs/eval_t3_${n}_$k.log" 2>&1) & CP[$k]=$!
  done
  wait "${CP[@]}"; kill "${SRVS[@]}" 2>/dev/null; wait "${SRVS[@]}" 2>/dev/null
  "$PY" - "$T/res" "$name" "$EP" <<'PY' | tee "$T/res/SUMMARY_$name.txt"
import sys, json, glob
rows = [r for f in glob.glob(f"{sys.argv[1]}/{sys.argv[2]}_*.json") for r in json.load(open(f))]
ok = sum(r["done"] and not r["collided"] for r in rows); col = sum(r["done"] and r["collided"] for r in rows)
lift = sum(r.get("obj_lift_max", 0) > 0.03 for r in rows); tasks = {r["task"] for r in rows}
anyok = len({r["task"] for r in rows if r["done"] and not r["collided"]})
print(f"  {sys.argv[2]}: 成功 {ok}/{len(rows)}(期待 {40 * int(sys.argv[3])})・衝突 {col}・掴み {lift}・1 回でも成功した課題 {anyok}/{len(tasks)}")
PY
  [ "$(cat "$T"/res/"${name}"_*.json 2>/dev/null | wc -c)" -gt 100 ] && touch "$T/res/DONE_$n"
  rm -rf "$m"; [ "$n" != 18000 ] && rm -rf "$T/ad_$n"
  dl <<'PY' || true
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path="/workspace/w/t3eval/res", path_in_repo="results/pod1009/t3", repo_id="katsukiono/parc2026-box",
    repo_type="dataset", commit_message="pod 10/09 t3 eval")
print("  結果を HF へ", flush=True)
PY
}

log "t2) ckpt を順に(18k → 27k → … → 90k)"
while :; do
  todo=$(steps)
  if [ -z "$todo" ]; then
    [ -f "$T/res/DONE_90000" ] && break
    sleep 300; continue
  fi
  measure "${todo%% *}" || { log "★ ${todo%% *} を飛ばす"; touch "$T/res/DONE_${todo%% *}"; }
done
log "T3EVAL_DONE"
