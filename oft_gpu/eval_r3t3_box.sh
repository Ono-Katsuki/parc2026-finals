#!/bin/bash
# ★ 10/31 T3 の学習(r3t3g)の ckpt を box で測る。eval_r3t3_mac.sh と同じ物差し・同じサーバ・同じ焼き方。記録 records/2026-10-30/r3x.md。
#   Mac を使わない理由: 空き 12GB に焼いたモデル(15GB)が入らない。box は /work に 1.4TB、GPU の推論で約 10 倍速い。
#   物差し(R2 の基準と同じ条件):
#     (1) u40 = 学習外 55 のうち init を作れた 40 課題 × 2(work/t3_u55・init work/t3_u55_init)。基準 1/80・掴み 9・最接近中央 20.6cm(手本 0 本の 30 課題)
#     (2) cond3 = R2 で被覆した 40 課題・照明/背景+カメラ+ノイズ 3 重ね・学習外 init × 1(work/t3_cond3・--cond-hard --cond-seed 951)。基準 18/40
#   焼き: /work/model_t3r2(学習の出発点 = R1 → r2t3f 63k → r2t3ft 9k の 2 段焼き = Mac の work/bake_t3 と同じ)に ckpt のアダプタを
#     soup_from_adapters.py(--a と --b に同じ ckpt = ただのマージ、CPU)。サーバ = R2 の T3 提出物の policy_server.py と hf_cache(Mac の work/t3zip_srv から写した
#     work/t3zip_srv_*)+ finals_sub/vendor(t3zip_srv と同じ中身)。env なしで起動。
#   GPU: OFT のサーバ 1 本 約 17GB → 空き 22GB を待つ(T3・r3t2m・r3t1ms2 と同じ GPU)。待つ間に新しい ckpt が来たら最新を測る(Mac 版と同じ)。
#   結果: ~/data/parc/r3t3_box/<レッグ>_<step>_{u40,cond3}.json・.log、要約は標準出力(~/data/parc/r3t3_box.log)。
#   usage: setsid nohup bash ~/r3x/eval_r3t3_box.sh >> ~/data/parc/r3t3_box.log 2>&1 < /dev/null &
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; OUT=$P/r3t3_box; mkdir -p "$OUT"; DONE=$OUT/done.txt; touch "$DONE"
LEG=${R3T3_LEG:-r3t3g}; RUN=/work/runs/${LEG}_s0; S=/work/r3t3_srv; PORT=${R3T3_EVAL_PORT:-8033}; PY=$HOME/venv_parc/bin/python
FINAL=${R3T3_FINAL:-72000}; NEED=${R3T3_EVAL_GPU_MIB:-22000}
say() { echo "$(date '+%m/%d %H:%M') r3t3_box: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PYTHONUNBUFFERED=1 MPLBACKEND=Agg   # ★ Jupyter から起こすと inline の backend を継いで LIBERO の import で落ちる
export PARC_FIN=${PARC_FIN:-/work/finrepo}   # ★ eval_t3_policy.py は本選リポの compe.t3(机の接触の守り)を読む。box は /work/finrepo(既定は Mac の ~/dev/PARC2026_final で 10/31 に空振り)
[ -f "$PARC_FIN/compe/t3/register.py" ] || { say "★ $PARC_FIN/compe/t3/register.py が無い(本選リポ)→ 止める"; exit 1; }
for f in work/t3_u55 work/t3_u55_init work/t3_cond3 work/t3_cond3_init work/t3_train/BENCH.json work/t3zip_srv_policy_server.py work/t3zip_srv_hf_cache \
         work/eval_t3_policy.py work/r3_eval_summary.py oft_gpu/soup_from_adapters.py finals_sub/vendor; do
  [ -e "$K/$f" ] || { say "★ $K/$f が無い → 止める"; exit 1; }
done
[ -f /work/model_t3r2/model-00004-of-00004.safetensors ] || { say "★ /work/model_t3r2(R2 の T3 最終の焼き)が無い"; exit 1; }
# ★ 途中 ckpt は ckpt_push.sh が保存直後に HF(HF_MODELS_USER の adapters/<レッグ>_s0/ckpt_N)へ上げてローカルから消す → HF から取る(Mac 版と同じ)
REPO=${HF_MODELS:-HF_MODELS_USER/parc2026-models}; TOKF=$P/.hf_token_models; DL=/work/r3t3_dl
latest() {   # HF にある ckpt のうち、まだ測っていない最大の step(adapter と頭部の 2 つがそろっているもの)
  HF_TOKEN=$(tr -d '\n' < "$TOKF") "$PY" - "$DONE" "$REPO" "$LEG" <<'PYL' 2>/dev/null
import os, sys
from huggingface_hub import HfApi
done = set(open(sys.argv[1]).read().split()); repo, leg = sys.argv[2], sys.argv[3]
a = HfApi(token=os.environ["HF_TOKEN"]); ok = []
try:
    fs = list(a.list_repo_tree(repo, path_in_repo=f"adapters/{leg}_s0", repo_type="dataset"))
except Exception:
    fs = []
for f in fs:
    if "/ckpt_" not in f.path:
        continue
    s = f.path.rsplit("_", 1)[1]
    if not s.isdigit() or s in done:
        continue
    names = {g.path.rsplit("/", 1)[1] for g in a.list_repo_tree(repo, path_in_repo=f.path, repo_type="dataset")}
    if "adapter_model.safetensors" in names and any("action_head" in x for x in names) and any("proprio_projector" in x for x in names):
        ok.append(int(s))
print(max(ok) if ok else "")
PYL
}
fetch() {   # fetch <step> → $DL/adapters/<レッグ>_s0/ckpt_<step>(optimizer.pt は取らない)
  rm -rf "$DL"; HF_TOKEN=$(tr -d '\n' < "$TOKF") "$PY" - "$1" "$REPO" "$LEG" "$DL" <<'PYF'
import os, sys
from huggingface_hub import snapshot_download
n, repo, leg, dst = sys.argv[1:5]
snapshot_download(repo, repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[f"adapters/{leg}_s0/ckpt_{n}/*"],
                  ignore_patterns=["*optimizer.pt"], local_dir=dst)
print("取得", f"adapters/{leg}_s0/ckpt_{n}")
PYF
}
run() {   # run <名前> <eval_t3_policy の追加引数...>
  local name=$1 i sp; shift
  ( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin "$PY" policy_server.py --port "$PORT" > "$OUT/srv_$name.log" 2>&1 ) &
  sp=$!   # exec なので $! がサーバ本体(名前で探すと自分の検索に一致する)
  for i in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$OUT/srv_$name.log" && { say "★ $name のサーバ起動失敗"; kill "$sp" 2>/dev/null; return 1; }; sleep 5; done
  grep -qi "could not load\|missing keys" "$OUT/srv_$name.log" && say "★ $name: 重みの読み込みに警告($OUT/srv_$name.log)"
  ( cd "$K" && "$PY" work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 "$@" \
      --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1 )
  say "  $name: $(cd "$K" && "$PY" work/r3_eval_summary.py "$OUT/$name.json" 2>&1 | tr '\n' ' ')"
  kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
  sleep 5
}
# ★ ほかの評価と重ねない(OFT のサーバ 17GB + π のサーバ 10〜18GB が同時に載ると学習の横で GPU が足りなくなる):
#   (a) R3T3_EVAL_AFTER の印(既定 r3t1ms2 の R3T1MS_DONE)が出るまで待つ (b) r3t2m の評価レーン(8460〜)が動いている間・評価の印が無い ckpt がある間は待つ
#   (c) r3t2m の次の ckpt(5 万ごと)まで R3T3_EVAL_GAP 分(既定 50)を切っていたら待つ(1 本の評価 約 30 分 + 焼き)
AFTER=${R3T3_EVAL_AFTER:-$P/r3t1ms2.log:R3T1MS_DONE}
lane_busy() { local k; for k in 0 1 2; do curl -s -o /dev/null -m 3 "http://127.0.0.1:$((8460 + k))/health" && return 0; done; return 1; }
ck_pending() { local d n s; for d in /work/pi/runs/pi_r3t2m/ckpt_*; do [ -f "$d/model.safetensors" ] || continue; n=${d##*_}
  for s in memE memG; do [ -f "$P/stamps/r3e_r3t2mc${n}_$s" ] || return 0; done; done; return 1; }
mins_to_next_ck() { local l; l=$(tail -c 3000 "$P/r3_train_r3t2m.log" 2>/dev/null | tr '\r' '\n' | grep -E '^\[sft\] [0-9]+/[0-9]+ .*残り [0-9]+分' | tail -1)
  [ -n "$l" ] || { echo 9999; return; }
  echo "$l" | sed -E 's/^\[sft\] ([0-9]+)\/([0-9]+) .*残り ([0-9]+)分.*/\1 \2 \3/' | { read -r n tot rem
    nx=$(( (n / 50000 + 1) * 50000 )); [ "$nx" -gt "$tot" ] && nx=$tot; [ "$tot" -gt "$n" ] && echo $(( rem * (nx - n) / (tot - n) )) || echo 9999; }; }
window_ok() { [ "$(gpu_free)" -ge "$NEED" ] && ! lane_busy && ! ck_pending && [ "$(mins_to_next_ck)" -ge "${R3T3_EVAL_GAP:-50}" ]; }
if [ -f "${AFTER%%:*}" ]; then
  say "待機: ${AFTER%%:*} の「${AFTER#*:}」"
  until grep -q "${AFTER#*:}" "${AFTER%%:*}" 2>/dev/null; do sleep 120; done
fi
say "待機: HF $REPO の adapters/${LEG}_s0 の ckpt(最終 $FINAL)・GPU の空き ${NEED} MiB・r3t2m の評価と重ねない"
while :; do
  n=$(latest)
  if [ -z "$n" ]; then grep -qx "$FINAL" "$DONE" && break; sleep 300; continue; fi
  until window_ok; do sleep 120; done
  n2=$(latest); [ -n "$n2" ] && n=$n2   # 待つ間に新しい ckpt が来ていれば最新へ
  fetch "$n" > "$OUT/fetch_$n.log" 2>&1 || { say "★ ckpt_$n の取得に失敗($OUT/fetch_$n.log)→ 10 分後にやり直す"; sleep 600; continue; }
  AD=$DL/adapters/${LEG}_s0/ckpt_$n
  [ -f "$AD/adapter_model.safetensors" ] || { say "★ $AD にアダプタが無い → 10 分後にやり直す"; sleep 600; continue; }
  say "ckpt_$n を R2 の T3 最終の上に焼く(GPU の空き $(gpu_free) MiB)"
  rm -rf "$S"; mkdir -p "$S/model_weights" /work/r3t3_ad
  rm -rf "/work/r3t3_ad/ckpt_$n"; cp -r "$AD" "/work/r3t3_ad/ckpt_$n"   # 頭部の名前を -- にそろえる(Mac 版と同じ)
  for f in /work/r3t3_ad/ckpt_$n/*__*_checkpoint.pt; do [ -e "$f" ] && mv "$f" "$(dirname "$f")/$(basename "$f" | sed 's/__/--/')"; done
  rm -f /work/r3t3_ad/ckpt_$n/optimizer.pt
  ( cd "$K" && "$PY" oft_gpu/soup_from_adapters.py --base /work/model_t3r2 --a "/work/r3t3_ad/ckpt_$n" --b "/work/r3t3_ad/ckpt_$n" \
      --vendor finals_sub/vendor --out "$S/model_weights/policy" ) > "$OUT/bake_$n.log" 2>&1 \
    || { say "★ 焼き失敗: $(tail -2 "$OUT/bake_$n.log" | tr '\n' ' ')"; echo "$n" >> "$DONE"; continue; }
  cp "$K/work/t3zip_srv_policy_server.py" "$S/policy_server.py"; ln -sfn "$K/finals_sub/vendor" "$S/vendor"
  mv "$S/model_weights/policy/action_head--150000_checkpoint.pt" "$S/model_weights/" 2>/dev/null
  mv "$S/model_weights/policy/proprio_projector--150000_checkpoint.pt" "$S/model_weights/" 2>/dev/null
  ln -sfn "$K/work/t3zip_srv_hf_cache" "$S/model_weights/hf_cache"; touch "$S/model_weights/policy/.complete"
  until window_ok; do sleep 60; done
  say "ckpt_$n を測る(1) u40 40 課題 × 2"
  run "${LEG}_${n}_u40" --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init
  say "ckpt_$n を測る(2) cond3 40 課題 × 1"
  run "${LEG}_${n}_cond3" --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init
  if [ -s "$OUT/${LEG}_${n}_u40.json" ] && [ -s "$OUT/${LEG}_${n}_cond3.json" ]; then echo "$n" >> "$DONE"
  else say "★ ckpt_$n の結果の JSON ができていない → 印を付けずに 10 分後にやり直す($OUT/${LEG}_${n}_*.log)"; sleep 600; fi
  command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push > /dev/null 2>&1 ) 9>/work/.push.lock
done
say "R3T3_BOX_DONE"
