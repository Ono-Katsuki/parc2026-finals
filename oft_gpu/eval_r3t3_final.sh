#!/bin/bash
# ★ 11/01 OFT の T3 の最終(r3t3g 72k)を、HF でなく手元のアダプタから焼いて測る(u40・cond3・g60)。記録 records/2026-10-30/r3x.md。
#   HF_MODELS_USER の HF が満杯(Private storage limit reached)で最終の退避が失敗 → box_chain は ~/data/parc/adapters/r3t3g_s0 に置いた(S3 にも上がる)。
#   eval_r3t3_box.sh は HF の ckpt しか見ないので最終に届かない → これで測る。焼き方・サーバ・物差しは eval_r3t3_box.sh / eval_r3t3_g60.sh と同じ。
#   結果 ~/data/parc/r3t3_box/r3t3g_72000_{u40,cond3,g60}.json。
#   usage: setsid nohup bash ~/r3x/eval_r3t3_final.sh >> ~/data/parc/r3t3_box.log 2>&1 < /dev/null &
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; OUT=$P/r3t3_box; mkdir -p "$OUT"; S=/work/r3t3_srv; PORT=${R3T3_EVAL_PORT:-8033}; PY=$HOME/venv_parc/bin/python
LEG=${R3T3_LEG:-r3t3g}; N=${R3T3_FINAL:-72000}; AD=${R3T3_LOCAL_AD:-$P/adapters/${LEG}_s0}; NEED=${R3T3_EVAL_GPU_MIB:-22000}
say() { echo "$(date '+%m/%d %H:%M') r3t3_final: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PARC_FIN=${PARC_FIN:-/work/finrepo}
[ -f "$AD/adapter_model.safetensors" ] || { say "★ $AD にアダプタが無い"; exit 1; }
[ -f /work/model_t3r2/model-00004-of-00004.safetensors ] || { say "★ /work/model_t3r2 が無い"; exit 1; }
say "${LEG} の最終($N、$AD)を R2 の T3 最終の上に焼く"
rm -rf "$S" "/work/r3t3_ad/ckpt_$N"; mkdir -p "$S/model_weights" /work/r3t3_ad/ckpt_$N
for f in "$AD"/*; do case $(basename "$f") in optimizer.pt) ;; *) cp -r "$f" "/work/r3t3_ad/ckpt_$N/";; esac; done
for f in /work/r3t3_ad/ckpt_$N/*__*_checkpoint.pt; do [ -e "$f" ] && mv "$f" "$(dirname "$f")/$(basename "$f" | sed 's/__/--/')"; done
( cd "$K" && "$PY" oft_gpu/soup_from_adapters.py --base /work/model_t3r2 --a "/work/r3t3_ad/ckpt_$N" --b "/work/r3t3_ad/ckpt_$N" \
    --vendor finals_sub/vendor --out "$S/model_weights/policy" ) > "$OUT/bake_$N.log" 2>&1 || { say "★ 焼き失敗: $(tail -2 "$OUT/bake_$N.log" | tr '\n' ' ')"; exit 1; }
cp "$K/work/t3zip_srv_policy_server.py" "$S/policy_server.py"; ln -sfn "$K/finals_sub/vendor" "$S/vendor"
mv "$S/model_weights/policy/action_head--150000_checkpoint.pt" "$S/model_weights/" 2>/dev/null
mv "$S/model_weights/policy/proprio_projector--150000_checkpoint.pt" "$S/model_weights/" 2>/dev/null
ln -sfn "$K/work/t3zip_srv_hf_cache" "$S/model_weights/hf_cache"; touch "$S/model_weights/policy/.complete"
run() {   # run <名前> <eval_t3_policy の追加引数...>
  local name=$1 i sp; shift
  [ -s "$OUT/$name.json" ] && { say "  $name は測り済み"; return 0; }
  until [ "$(gpu_free)" -ge "$NEED" ]; do sleep 60; done
  ( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin "$PY" policy_server.py --port "$PORT" > "$OUT/srv_$name.log" 2>&1 ) &
  sp=$!
  for i in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$OUT/srv_$name.log" && { say "★ $name のサーバ起動失敗"; kill "$sp" 2>/dev/null; return 1; }; sleep 5; done
  grep -qi "could not load\|missing keys" "$OUT/srv_$name.log" && say "★ $name: 重みの読み込みに警告($OUT/srv_$name.log)"
  ( cd "$K" && "$PY" work/eval_t3_policy.py --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 "$@" --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1 )
  say "  $name: $(cd "$K" && "$PY" work/r3_eval_summary.py "$OUT/$name.json" 2>&1 | tr '\n' ' ')"
  kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null; sleep 5
}
run "${LEG}_${N}_g60" --meta work/t3_grid/BENCH.json --bddl-dir /work/t3_g60_bddl --episodes 1 --cond-hard --cond-seed 961 --init-dir /work/t3_g60_init
run "${LEG}_${N}_cond3" --meta work/t3_train/BENCH.json --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init
run "${LEG}_${N}_u40" --meta work/t3_train/BENCH.json --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init
grep -qx "$N" "$OUT/done.txt" 2>/dev/null || echo "$N" >> "$OUT/done.txt"
command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push > /dev/null 2>&1 ) 9>/work/.push.lock
say "R3T3_FINAL_DONE"
