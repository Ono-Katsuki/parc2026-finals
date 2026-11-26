#!/bin/bash
# 2026-09-29 π₀.₅ フルパラ微調整のスモーク(box = 運営 RTX PRO 6000 96GB)。ユーザーの指示。
# 確かめること: (1) 全パラ fp32 master + AdamW が 96GB に乗るか  (2) joint 経路の秒/step(LoRA 面との比)
#               (3) 300 step 学習 → --save-full の checkpoint が、採点と同じ policy_server 経路で動いて成功を出すか
# 使い方(box の Terminal。トークン 2 本を先に置く: ~/data/parc/.hf_token(main) と ~/data/parc/.hf_token_data2(HF_DATA2_USER)):
#   mkdir -p /work/pi && cd /work/pi && python3 -m venv vb && vb/bin/pip install -q huggingface_hub \
#   && HF_TOKEN=$(cat ~/data/parc/.hf_token) vb/bin/python -c "from huggingface_hub import hf_hub_download as d;print(d('katsukiono/parc2026-box','code/kit.tar.zst',repo_type='dataset',local_dir='/work/dl'))" \
#   && mkdir -p kit && tar --zstd -xf /work/dl/code/kit.tar.zst -C kit && nohup bash kit/oft_gpu/pi_box_smoke.sh > ~/data/parc/pi_smoke.log 2>&1 &
# 所要の見込み: 環境 15 分 + 重み/データ 10 分 + ベンチ 5 分 + 300 step 5〜10 分 + 評価 10 分 ≈ 1 時間。終わったら PI_BOX_SMOKE_DONE。
set -uo pipefail; export ROOT=${ROOT:-/work}
# Runpod で回すなら ROOT=/workspace P=/workspace/parc を渡す
ROOT=${ROOT:-/work}; W=$ROOT/pi; P=${P:-$HOME/data/parc}; VENV=${VENV:-$HOME/venv_pi}; PY=$VENV/bin/python; VB=$W/vb
STEPS=${STEPS:-300}; BATCH=${BATCH:-8}; CAP=${CAP:-400}; EVAL_TASKS=${EVAL_TASKS:-4}; EVAL_EPS=${EVAL_EPS:-2}
say() { echo "$(date '+%m/%d %H:%M') $*"; }
mkdir -p "$W" "$P" "$ROOT/dl" "$ROOT/hf"
export HF_HUB_CACHE=$ROOT/hf HF_HOME=$ROOT/hf
TOK_MAIN=$(cat "$P/.hf_token" 2>/dev/null || cat "$HOME/.cache/huggingface/token" 2>/dev/null || true)
TOK_D2=$(cat "$P/.hf_token_data2" 2>/dev/null || true)
[ -n "$TOK_MAIN" ] || { say "★ $P/.hf_token(main)が無い"; exit 1; }
[ -n "$TOK_D2" ] || { say "★ $P/.hf_token_data2(HF_DATA2_USER)が無い"; exit 1; }
[ -x "$VB/bin/python" ] || { python3 -m venv "$VB" && "$VB/bin/pip" install -q --upgrade pip huggingface_hub; }
command -v zstd >/dev/null || "$VB/bin/pip" install -q zstandard >/dev/null 2>&1 || true

fetch() {  # fetch <repo> <repo内パス> <展開先> <token>
  local f
  f=$(HF_TOKEN=$4 "$VB/bin/python" - "$1" "$2" <<'PY'
import sys, os
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], repo_type="dataset", local_dir=os.environ.get("ROOT","/work")+"/dl"))
PY
) || return 1
  mkdir -p "$3"; tar --zstd --no-same-owner -xf "$f" -C "$3" || return 1; rm -f "$f"
}

# ===== 1) kit(コード) + π 同梱物(finals_pi のサーバ・前処理設定・vendor lerobot) =====
KIT=$W/kit
[ -f "$KIT/work/train_sft_pi05_fast.py" ] || { say "1) kit"; fetch katsukiono/parc2026-box code/kit.tar.zst "$KIT" "$TOK_MAIN" || exit 1; }
[ -f "$KIT/finals_pi/policy_server.py" ] || { say "1) π kit"; fetch katsukiono/parc2026-box pi_pod/pi_box_kit.tar.zst "$KIT" "$TOK_MAIN" || exit 1; }
mkdir -p "$HOME/dev"; ln -sfn "$KIT" "$HOME/dev/PARC2026_pre"

# ===== 2) LIBERO-plus(コード+アセット) と finrepo(公式ハーネス) =====
LP=$W/LIBERO-plus; FIN=$W/finrepo
if [ ! -f "$LP/libero/libero/__init__.py" ]; then
  say "2) LIBERO-plus"; mkdir -p "$LP"; fetch katsukiono/parc2026-box code/libero_code.tar.zst "$LP" "$TOK_MAIN" || exit 1
  [ -f "$LP/libero/libero/__init__.py" ] || { sub=$(ls -d "$LP"/*/ | head -1); mv "$sub"* "$LP"/ 2>/dev/null; rmdir "$sub" 2>/dev/null; }
fi
[ "$(ls "$LP/libero/libero/assets/textures" 2>/dev/null | wc -l)" -ge 50 ] || { say "2) assets"; fetch katsukiono/parc2026-box assets/libero_assets.tar.zst "$LP/libero/libero" "$TOK_MAIN" || exit 1; }
if [ ! -f "$FIN/evaluate.sh" ]; then
  say "2) finrepo"; mkdir -p "$FIN"; fetch katsukiono/parc2026-box code/finrepo.tar.zst "$FIN" "$TOK_MAIN" || exit 1
  [ -f "$FIN/evaluate.sh" ] || { sub=$(ls -d "$FIN"/*/ | head -1); mv "$sub"* "$FIN"/ 2>/dev/null; rmdir "$sub" 2>/dev/null; }
fi
ln -sfn "$LP" "$HOME/dev/LIBERO-plus"; ln -sfn "$FIN" "$HOME/dev/PARC2026_final"
mkdir -p ~/.libero; L=$LP/libero/libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/datasets\nassets: %s/assets\n" $L $L $L $L $L > ~/.libero/config.yaml

# ===== 3) venv_pi(torch cu130 + finals_pi requirements + sim) — Pod レシピ(rp_pi_pod.sh)と同じ =====
if [ ! -f "$VENV/pi_ok" ]; then
  say "3) venv_pi"
  [ -x "$PY" ] || { (command -v python3.10 >/dev/null && python3.10 -m venv "$VENV") || python3 -m venv "$VENV"; }
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 || "$VENV/bin/pip" install -q torch==2.11.0 torchvision==0.26.0
  grep -viE "^(torch|torchvision)" "$KIT/finals_pi/requirements.txt" > "$W/req_pi.txt"
  "$VENV/bin/pip" install -q -r "$W/req_pi.txt" || { say "★ finals_pi requirements 失敗"; exit 1; }
  "$VENV/bin/pip" install -q mujoco==3.7.0 robosuite==1.4.0 termcolor numpy==1.26.4 "gym==0.25.2" bddl==3.6.0 scikit-image scipy matplotlib easydict "imageio[ffmpeg]" thop future hydra-core
  "$VENV/bin/pip" install -q -e "$LP" 2>/dev/null || say "(libero editable install 失敗 → PYTHONPATH で使う)"
  "$VENV/bin/pip" install -q "opencv-python-headless==4.11.0.86"
  PYTHONPATH="$LP:$KIT" "$PY" - <<'PY' || exit 1
import torch, transformers, mujoco, robosuite, numpy, msgpack, fastapi
assert torch.cuda.is_available(), "★ CUDA が見えない"
print("  torch", torch.__version__, torch.cuda.get_device_name(0), "| transformers", transformers.__version__, "| numpy", numpy.__version__, "| mujoco", mujoco.__version__)
import libero
PY
  touch "$VENV/pi_ok"
fi
ln -sfn "$VENV" "$KIT/venv"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1

# ===== 4) 重み: 手元の finals_pi/model_weights/policy は公開 lerobot/pi05_libero_finetuned_v044 と同じ(v044 同定済み)。
#          model.safetensors だけ公開ハブから取り、config/前処理設定は同梱の手元版を使う =====
POL=$KIT/finals_pi/model_weights/policy
[ -d "$POL.base" ] && { rm -f "$POL"; ln -sfn "$POL.base" "$POL"; }   # 再実行時: 前回の評価で差し替えた symlink をベースに戻す
if [ ! -f "$POL/model.safetensors" ]; then
  say "4) 重み(公開ハブ)"
  "$VB/bin/python" - "$POL" <<'PY' || exit 1
import sys, os, shutil
from huggingface_hub import hf_hub_download
f = hf_hub_download("lerobot/pi05_libero_finetuned_v044", "model.safetensors", local_dir=os.environ.get("ROOT","/work")+"/dl/v044")
shutil.move(f, sys.argv[1] + "/model.safetensors"); print("  model.safetensors →", sys.argv[1])
PY
fi
ls -la "$POL" | awk '{print "   ", $5, $9}'

# ===== 5) データ: HF_DATA2_USER の Mac 収集 rb プール(OFT 産 stride 8 / π 産 stride 10) → 配合(GROUPS.json) =====
POOLS=$W/pools; mkdir -p "$POOLS"
for pl in pool_mac_t12_rb pool_mac_t12_pi_rb; do
  [ "$(ls "$POOLS/$pl" 2>/dev/null | wc -l)" -ge 500 ] && continue
  say "5) $pl"
  HF_TOKEN=$TOK_D2 "$VB/bin/python" - "$pl" "$POOLS" <<'PY' || exit 1
import sys, os
from huggingface_hub import snapshot_download
pl, dst = sys.argv[1:3]
p = snapshot_download("HF_DATA2_USER/parc2026-data2", repo_type="dataset", allow_patterns=[pl + "/*"], local_dir=dst + "/_dl")
os.rename(os.path.join(p, pl), os.path.join(dst, pl)); print("  fetched", pl, len(os.listdir(os.path.join(dst, pl))))
PY
done
MIX=$W/mix
if [ ! -f "$MIX/GROUPS.json" ]; then
  say "5) make_mix(cap $CAP)"
  "$PY" "$KIT/oft_gpu/make_mix.py" --leg bal --cap "$CAP" --max-dup 1 --task-cap 0 \
    --cats "Background Textures,Light Conditions,Objects Layout,Robot Initial States,Sensor Noise,Camera Viewpoints" --cap-min-excl "Language Instructions" \
    --sources "$POOLS/pool_mac_t12_rb,$POOLS/pool_mac_t12_pi_rb" --jerk-cache "$W/jerk_cache.json" --tc "$KIT/work/evalcfg/tc.json" \
    --out "$MIX" --meta-out "$W/mix_meta.json" > "$W/mix.log" 2>&1 || { say "★ make_mix 失敗"; tail -20 "$W/mix.log"; exit 1; }
  cat "$MIX/GROUPS.json"; echo
fi

# ===== 6) ベンチ 20 step: full(joint) vs LoRA(expert_vislora、joint に自動で落ちる) =====
cd "$KIT"
gpumon() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > "$1" 2>/dev/null & echo $!; }
COMMON=(--policy "$POL" --data "$MIX" --holdout 0 --holdout-file "$W/holdout_none.txt" --device cuda --suffix-dtype fp32 --batch "$BATCH" --lr 2.5e-5)
for sf in full expert_vislora; do
  say "6) ベンチ $sf (batch $BATCH, 20 step)"
  m=$(gpumon "$W/gpu_bench_$sf.log")
  "$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --surface "$sf" --path joint --k-noise 1 --bench 20 --out "$W/bench_$sf" > "$W/bench_$sf.log" 2>&1
  rc=$?; kill $m 2>/dev/null
  grep -E "学習対象|経路=|ベンチ完了|flow サンプル|Traceback|Error|OutOfMemory" "$W/bench_$sf.log" | tail -6
  say "   rc=$rc / GPU 最大 $(sort -n "$W/gpu_bench_$sf.log" | tail -1) MiB"
  [ $rc -eq 0 ] || { [ "$sf" = full ] && { say "★ full のベンチが失敗(乗らない/落ちる)。ログ: $W/bench_full.log"; cp "$W"/bench_*.log "$W"/gpu_*.log "$P/" 2>/dev/null; echo PI_BOX_SMOKE_FAILED; exit 1; }; }
done

# ===== 7) full を $STEPS step 学習 → checkpoint(bf16) =====
say "7) full $STEPS step 学習"
m=$(gpumon "$W/gpu_train_full.log")
"$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --surface full --path joint --k-noise 1 --steps "$STEPS" --save-every 0 --save-full --out "$W/sft_full_smoke" > "$W/train_full.log" 2>&1
rc=$?; kill $m 2>/dev/null
grep -E "学習対象|step .*loss|保存|Traceback|Error|OutOfMemory" "$W/train_full.log" | tail -8
say "   rc=$rc / GPU 最大 $(sort -n "$W/gpu_train_full.log" | tail -1) MiB / checkpoint: $(du -sh "$W/sft_full_smoke/checkpoint" 2>/dev/null | cut -f1)"
[ $rc -eq 0 ] && [ -f "$W/sft_full_smoke/checkpoint/model.safetensors" ] || { say "★ 学習か保存が失敗"; cp "$W"/*.log "$P/" 2>/dev/null; echo PI_BOX_SMOKE_FAILED; exit 1; }
"$PY" - "$W/sft_full_smoke/checkpoint/model.safetensors" "$POL/model.safetensors" <<'PY'
import sys, torch
from safetensors import safe_open
a, b = sys.argv[1:3]; n = same = 0; mx = 0.0
with safe_open(a, "pt") as fa, safe_open(b, "pt") as fb:
    ka = set(fa.keys()); kb = set(fb.keys()); print("  tensors:", len(ka), "| ベースに無い/余る:", len(ka - kb), len(kb - ka))
    for k in sorted(ka & kb)[:4000]:
        ta, tb = fa.get_tensor(k), fb.get_tensor(k); n += 1
        if ta.dtype != tb.dtype: print("  ★ dtype 違い", k, ta.dtype, tb.dtype)
        d = (ta.float() - tb.float()).abs().max().item(); mx = max(mx, d); same += (d == 0)
print(f"  比較 {n} テンソル: 不変 {same} / 最大|差| {mx:.3e}(全部不変なら学習が効いていない)")
PY

# ===== 8) 採点と同じ経路で評価: policy_server(finals_pi) + collect_dpo(PARC_EVAL=1)。ベース vs スモーク ckpt =====
head -n "$EVAL_TASKS" "$KIT/work/evalcfg/t2_tasks.txt" > "$W/t2_probe.txt"
[ -d "$POL.base" ] || mv "$POL" "$POL.base"   # サーバは model_weights/policy 固定なので、評価対象をそこへ symlink で差し替える(採点と同じ経路)
eval_one() {  # eval_one <policy dir> <tag>
  local pol=$1 tag=$2 port=8451 srv
  rm -f "$POL"; ln -sfn "$pol" "$POL"
  "$PY" finals_pi/policy_server.py --port $port > "$W/srv_$tag.log" 2>&1 &
  srv=$!
  for i in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$port/health" && break; grep -q Traceback "$W/srv_$tag.log" && break; sleep 5; done
  env PARC_POLICY_URL="http://127.0.0.1:$port" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 \
      PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$W/t2_probe.txt" PARC_TASKS_LENIENT=1 \
      PARC_OUT="$W/eval_$tag" PARC_MODEL_PATH="$pol" PARC_T1_TASKS_CSV="$W/t1csv_$tag.csv" \
      "$PY" work/collect_dpo.py "$EVAL_EPS" "$EVAL_TASKS" > "$W/eval_$tag.log" 2>&1
  kill $srv 2>/dev/null; wait $srv 2>/dev/null
  grep -E "完了:|Traceback" "$W/eval_$tag.log" | tail -2; grep -c Traceback "$W/srv_$tag.log" | sed 's/^/   server Traceback 行数: /'
}
say "8) 評価 ベース($EVAL_TASKS タスク × $EVAL_EPS ep)"; eval_one "$POL.base" base
say "8) 評価 スモーク ckpt"; eval_one "$W/sft_full_smoke/checkpoint" smoke

# ===== 9) 片付け: ログを永続側へ、7GB の ckpt はローカル(scratch)に残す(必要なら HF へ) =====
cp "$W"/*.log "$W"/gpu_*.log "$W/mix.log" "$P/" 2>/dev/null; cp "$MIX/MIX.md" "$P/pi_smoke_mix.md" 2>/dev/null
say "PI_BOX_SMOKE_DONE (ckpt: $W/sft_full_smoke/checkpoint、ログ: $P/)"
