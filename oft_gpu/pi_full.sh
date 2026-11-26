#!/bin/bash
# 2026-10-01 π₀.₅ フルパラ(全パラメータ、fp32 master + AdamW)を T1/T2 の配合で学習 → t2 / t1r / l90b で測る(box、RTX PRO 6000 96GB)。
# ユーザーの指示。
# 単独のスモークはしない代わりに、本番の中で (a) 20 step のベンチ(乗るか・秒/step、乗らなければ batch を半分)
# (b) PI_CHECK_STEP(既定 500)で書いた checkpoint を採点と同じ policy_server 経路で 1 タスク動かす(読めなければ学習を止める) を入れる。
# 続きから: 学習は --resume-dir $P/resume_pi/<TAG>(~/data = S3 に push される)。止まる前の合図($ROOT/.save_now、deadline_guard.sh)で
#   再開点(学習対象 fp32 12GB + AdamW のモーメント bf16 12GB)を書く。次の起動でこのスクリプトをもう一度起こせば続きから。
# 前提: box_chain.sh のセル 1(kit・LIBERO-plus・assets)が済み、配合 PI_DATA(既定 /work/data_r2r1mix = OFT の r2r1mix と同じ)がある。
# 使い方(check.ipynb から Popen、別セッション):
#   TAG=r1mix bash /work/kit/oft_gpu/pi_full.sh >> ~/data/parc/pi_full.log 2>&1
# ノブ: TAG PI_DATA PI_STEPS(既定 24000) PI_CKPTS(既定 "6000,12000,18000") PI_BATCH(既定 8) PI_LR(既定 2.5e-5) PI_CHECK_STEP(500)
#       PI_END_BY(epoch 秒。その時刻までに学習を終える step 数にする) PI_RESD(再開点の置き場)
#       PI_GPU_NEED_MIB(学習を始める GPU の空き、既定 70000) PI_EVAL_PAR(評価の並列、既定 2) PI_EVAL_CKPTS(学習後に測る ckpt、既定 "final 12000")
set -uo pipefail
export ROOT=${ROOT:-/work}
KIT=${KIT:-$ROOT/kit}; LP=${LP:-$ROOT/LIBERO-plus}; W=$ROOT/pi; P=${P:-$HOME/data/parc}; ST=$P/stamps; RES=$P/results
VENV=${VENV:-$HOME/venv_pi}; PY=$VENV/bin/python; VB=$W/vb
TAG=${TAG:-r1mix}; PI_DATA=${PI_DATA:-$ROOT/data_r2r1mix}
PI_STEPS=${PI_STEPS:-24000}; PI_CKPTS=${PI_CKPTS:-6000,12000,18000}; PI_BATCH=${PI_BATCH:-8}; PI_LR=${PI_LR:-2.5e-5}
PI_CHECK_STEP=${PI_CHECK_STEP:-500}; PI_GPU_NEED_MIB=${PI_GPU_NEED_MIB:-70000}; PI_EVAL_PAR=${PI_EVAL_PAR:-2}
PI_EVAL_CKPTS=${PI_EVAL_CKPTS:-final 12000}
RUN=$W/runs/pi_$TAG; RESD=${PI_RESD:-$P/resume_pi/$TAG}
# ★ 10/02 再開点は約 24GB(fp32 12GB + モーメント 12GB)。~/data の空きが足りなければ NVMe に置く(枠切れで消える = 続きからは同じセッション内だけ)
mkdir -p "$(dirname "$RESD")"
if [ -z "${PI_RESD:-}" ] && [ "$(df -BG --output=avail "$(dirname "$RESD")" | tail -1 | tr -dc 0-9)" -lt 30 ]; then
  echo "★ $(dirname "$RESD") の空きが 30GB 未満 → 再開点は $W/resume_$TAG(NVMe、枠切れで消える)"; RESD=$W/resume_$TAG
fi
mkdir -p "$W" "$P" "$ST" "$RES" "$ROOT/dl" "$ROOT/hf" "$RUN" "$(dirname "$RESD")"
export HF_HUB_CACHE=$ROOT/hf HF_HOME=$ROOT/hf
# ★ 10/02 ここで HF_HUB_CACHE を $ROOT/hf に向けるので、同梱の hf_cache(finals_pi/model_weights/hf_cache)のトークナイザが見えず
#   ベンチが「couldn't connect to huggingface.co」で全 batch 落ち、「乗らない」と誤判定していた → 同梱のものを $ROOT/hf に繋ぐ
link_tokenizer() {
  local t=models--google--paligemma-3b-pt-224 s
  for s in "$KIT/finals_pi/model_weights/hf_cache/$t" "$KIT/finals_pi/model_weights/hf_cache/hub/$t"; do
    [ -d "$s/snapshots" ] && { [ -e "$ROOT/hf/$t" ] || ln -sfn "$s" "$ROOT/hf/$t"; return 0; }
  done
  return 1
}
say() { echo -e "\n########## $(date '+%m/%d %H:%M') pi_full[$TAG]: $* ##########"; }
stamp() { touch "$ST/$1"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
TOK_MAIN=$(cat "$P/.hf_token" 2>/dev/null || cat "$HOME/hf_token_main.txt" 2>/dev/null || true)
[ -n "$TOK_MAIN" ] || { say "★ HF トークン(main)が無い($P/.hf_token)"; exit 1; }
[ -f "$PI_DATA/GROUPS.json" ] || { say "★ 配合 $PI_DATA が無い(先に OFT の学習レーンで r2r1mix の s10 を)"; exit 1; }
[ -f "$LP/libero/libero/__init__.py" ] || { say "★ LIBERO-plus が無い($LP、box_chain のセル 1 が先)"; exit 1; }
[ -x "$VB/bin/python" ] || { python3 -m venv "$VB" && "$VB/bin/pip" install -q --upgrade pip huggingface_hub zstandard; }

fetch() {  # fetch <repo> <repo内パス> <展開先>
  local f
  f=$(HF_TOKEN=$TOK_MAIN "$VB/bin/python" - "$1" "$2" <<'PY'
import sys, os
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], repo_type="dataset", local_dir=os.environ.get("ROOT", "/work") + "/dl"))
PY
) || return 1
  mkdir -p "$3"; tar --zstd --no-same-owner -xf "$f" -C "$3" || return 1; rm -f "$f"
}

# ===== 1) π 同梱物(finals_pi のサーバ・前処理設定・vendor lerobot・pool_labels.csv)を kit に重ねる =====
# ★ 10/02 本体の kit にも finals_pi/ はある(重みと前処理設定の無い版)ので、前処理設定(policy/config.json)の有無で見る
if [ ! -f "$KIT/finals_pi/model_weights/policy/config.json" ] || [ ! -f "$KIT/finals_pi/policy_server.py" ] || [ ! -f "$KIT/work/pool_labels.csv" ]; then
  say "1) π 同梱物"; fetch katsukiono/parc2026-box pi_pod/pi_box_kit.tar.zst "$KIT" || { say "★ π 同梱物の取得失敗"; exit 1; }
fi
link_tokenizer || { say "★ PaliGemma のトークナイザが同梱物に無い($KIT/finals_pi/model_weights/hf_cache)"; exit 1; }
mkdir -p "$HOME/dev"; [ -e "$HOME/dev/PARC2026_pre" ] || ln -sfn "$KIT" "$HOME/dev/PARC2026_pre"; [ -e "$HOME/dev/LIBERO-plus" ] || ln -sfn "$LP" "$HOME/dev/LIBERO-plus"

# ===== 2) venv_pi(Pod レシピ = pi_box_smoke.sh と同じ) =====
if [ ! -f "$VENV/pi_ok" ]; then
  say "2) venv_pi(約 15 分)"
  [ -x "$PY" ] || { (command -v python3.10 >/dev/null && python3.10 -m venv "$VENV") || python3 -m venv "$VENV"; }
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 || "$VENV/bin/pip" install -q torch==2.11.0 torchvision==0.26.0
  grep -viE "^(torch|torchvision)" "$KIT/finals_pi/requirements.txt" > "$W/req_pi.txt"
  "$VENV/bin/pip" install -q -r "$W/req_pi.txt" || { say "★ finals_pi requirements 失敗"; exit 1; }
  "$VENV/bin/pip" install -q mujoco==3.7.0 robosuite==1.4.0 termcolor numpy==1.26.4 "gym==0.25.2" bddl==3.6.0 scikit-image scipy matplotlib easydict "imageio[ffmpeg]" thop future hydra-core
  "$VENV/bin/pip" install -q -e "$LP" 2>/dev/null || say "(libero editable install 失敗 → PYTHONPATH で使う)"
  "$VENV/bin/pip" install -q "opencv-python-headless==4.11.0.86"
  "$VENV/bin/pip" install -q Wand || say "(Wand 失敗: 動きぶれのタスクが測れない)"   # ★ Sensor Noise の動きぶれ(box_chain の s03c と同じ。ImageMagick は box_chain が入れる)
  PYTHONPATH="$LP:$KIT" "$PY" - <<'PY' || exit 1
import torch, transformers, mujoco, robosuite, numpy, msgpack, fastapi
assert torch.cuda.is_available(), "★ CUDA が見えない"
print("  torch", torch.__version__, torch.cuda.get_device_name(0), "| transformers", transformers.__version__, "| numpy", numpy.__version__)
import libero
PY
  touch "$VENV/pi_ok"
fi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1

# ===== 3) 重み: 公開 lerobot/pi05_libero_finetuned_v044(手元の「素」と同一、09/12 同定)の model.safetensors + 同梱の設定 =====
POL=$KIT/finals_pi/model_weights/policy
if [ ! -f "$POL/model.safetensors" ]; then
  say "3) 重み(公開ハブ v044)"
  "$VB/bin/python" - "$POL" <<'PY' || exit 1
import sys, os, shutil
from huggingface_hub import hf_hub_download
f = hf_hub_download("lerobot/pi05_libero_finetuned_v044", "model.safetensors", local_dir=os.environ.get("ROOT", "/work") + "/dl/v044")
shutil.move(f, sys.argv[1] + "/model.safetensors"); print("  model.safetensors →", sys.argv[1])
PY
fi

# ★ 10/02 PI_PREP_ONLY=1: GPU を使わない準備(同梱物・venv_pi・重み)だけして抜ける(OFT の学習中に先に済ませる)
[ "${PI_PREP_ONLY:-0}" = 1 ] && { say "準備だけ済んだ(PI_PREP_ONLY)"; exit 0; }

# ===== 評価: 採点と同じ policy_server(finals_pi)+ collect_dpo(PARC_EVAL=1)。サーバは自分の場所の model_weights/policy を読むので、
#   収集器ごとにサーバの置き場を作る(policy_server.py は写し = __file__ の resolve が元に戻らないように、vendor は symlink)=====
srv_dir() {  # srv_dir <k> <ckpt dir> → 置き場を echo
  local d=$W/srv_$1
  rm -rf "$d"; mkdir -p "$d/model_weights"
  cp "$KIT/finals_pi/policy_server.py" "$d/"; ln -s "$KIT/finals_pi/vendor" "$d/vendor"; ln -s "$2" "$d/model_weights/policy"
  echo "$d"
}
pi_eval() {  # pi_eval <ckpt dir> <名前> <物差し> [TC] [ep 数]: 並列 PI_EVAL_PAR 本、途中結果は ~/data/parc/evalpart(続きから)
  local ck=$1 name=$2 tf=$KIT/work/evalcfg/$3 tc=${4:-$KIT/work/evalcfg/tc.json} eps=${5:-4} out=$P/evalpart/eval_$2 par=$PI_EVAL_PAR k pids=() srvs=()
  [ -f "$ST/s60_t12_$name" ] && { echo "(済み: $name)"; return 0; }
  [ -s "$tf" ] || { echo "★ 物差し $tf が無い"; return 1; }
  say "評価 $name($3、${par} 本)"
  mkdir -p "$out" "$W/evalshard"
  awk -v n="$par" -v d="$W/evalshard/${name}_" '{ print > (d (NR-1) % n ".txt") }' "$tf"
  for k in $(seq 0 $((par - 1))); do
    local sd; sd=$(srv_dir "$k" "$ck")
    "$PY" "$sd/policy_server.py" --port $((8450 + k)) > "$P/pi_srv_${name}_$k.log" 2>&1 & srvs+=($!)
  done
  for k in $(seq 0 $((par - 1))); do
    for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((8450 + k))/health" && break; grep -q Traceback "$P/pi_srv_${name}_$k.log" && break; sleep 5; done
    [ -s "$W/evalshard/${name}_$k.txt" ] || continue
    env PARC_POLICY_URL="http://127.0.0.1:$((8450 + k))" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_TASKS_LENIENT=1 \
        PARC_TC="$tc" PARC_TASKS="$W/evalshard/${name}_$k.txt" PARC_OUT="$out" PARC_MODEL_PATH="$ck" PARC_T1_TASKS_CSV="$W/t1csv_${name}_$k.csv" \
        "$PY" "$KIT/work/collect_dpo.py" "$eps" "$(grep -c . "$W/evalshard/${name}_$k.txt")" > "$P/pi_eval_${name}.log.$k" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for s in "${srvs[@]}"; do kill "$s" 2>/dev/null; wait "$s" 2>/dev/null; done
  local nt; nt=$(grep -c . "$tf"); local got; got=$(ls "$out" 2>/dev/null | grep -c npz)
  echo "  $name: $got / $nt タスク"
  if [ "$got" -ge $((nt * 95 / 100)) ]; then
    rm -rf "$RES/eval_$name"; cp -r "$out" "$RES/eval_$name"; touch "$RES/eval_$name/DONE"; stamp "s60_t12_$name"
  else echo "★ $name は欠けが多い($got/$nt)→ 印を付けない(次の起動で続きから)"; fi
}

# ===== 4) ベンチ 20 step(乗るか・秒/step)。乗らなければ batch を半分 =====
cd "$KIT"
COMMON=(--policy "$POL" --data "$PI_DATA" --labels "$KIT/work/pool_labels.csv" --holdout 0 --holdout-file "$W/holdout_none.txt"
        --device cuda --suffix-dtype fp32 --lr "$PI_LR" --surface full --path joint --k-noise 1)
# OFT の評価レーンに GPU を空けさせる(学習レーンと同じ印。評価は次の物差しから並列を減らす)
touch "$ROOT/.train_pending"
for _ in $(seq 1 180); do f=$(gpu_free); [ -n "$f" ] && [ "$f" -ge "$PI_GPU_NEED_MIB" ] && break; sleep 20; done
say "GPU の空き $(gpu_free) MiB(要 $PI_GPU_NEED_MIB)"
B=$PI_BATCH
if [ ! -s "$RUN/bench.txt" ]; then
  while [ "$B" -ge 1 ]; do
    say "4) ベンチ full batch $B(20 step)"
    "$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --batch "$B" --bench 20 --out "$RUN/bench" > "$P/pi_bench_$TAG.log" 2>&1
    if grep -q "ベンチ完了" "$P/pi_bench_$TAG.log"; then
      { echo "BATCH=$B"; grep -E "秒/step|本/秒" "$P/pi_bench_$TAG.log"; } > "$RUN/bench.txt"; break
    fi
    grep -E "OutOfMemory|Traceback|Error" "$P/pi_bench_$TAG.log" | tail -3
    # ★ 10/02 OOM 以外(トークナイザ・データの読み込みなど)で落ちたら batch を半分にしても同じ。「乗らない」と誤判定していた
    grep -q -E "OutOfMemory|out of memory" "$P/pi_bench_$TAG.log" || { say "★ ベンチが OOM 以外で落ちた(上のエラー)→ 止める。$P/pi_bench_$TAG.log"; rm -f "$ROOT/.train_pending"; exit 1; }
    B=$((B / 2))
  done
  [ -s "$RUN/bench.txt" ] || { say "★ ベンチ全滅(乗らない)"; rm -f "$ROOT/.train_pending"; exit 1; }
fi
cat "$RUN/bench.txt"; B=$(grep "^BATCH=" "$RUN/bench.txt" | cut -d= -f2)

# ===== 4b) 続きからの試験(初回だけ、約 5 分): 12 step を通しで / 6 step で再開点を書いて抜ける → 続きから 12 step。step 12 の loss が一致するか =====
if [ "${PI_RESUME_TEST:-1}" = 1 ] && [ ! -f "$ST/p12_pi_resume_ok" ]; then
  say "4b) 続きからの試験(batch 2、12 step)"
  T=$W/resume_test; rm -rf "$T"; mkdir -p "$T"
  "$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --batch 2 --steps 12 --warmup-frac 0 --out "$T/a" > "$T/a.log" 2>&1
  PARC_SAVE_NOW_AT=6 PARC_EXIT_AFTER_SAVE=1 "$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --batch 2 --steps 12 --warmup-frac 0 --resume-dir "$T/rd" --out "$T/b" > "$T/b.log" 2>&1
  "$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --batch 2 --steps 12 --warmup-frac 0 --resume-dir "$T/rd" --out "$T/b" > "$T/c.log" 2>&1
  la=$(grep -o '"step": 12, "loss": [0-9.e-]*' "$T/a/metrics.jsonl" | tail -1 | awk '{print $4}')
  lc=$(grep -o '"step": 12, "loss": [0-9.e-]*' "$T/b/metrics.jsonl" | tail -1 | awk '{print $4}')
  grep -h "★ 再開点\|★ --resume-dir\|Traceback" "$T"/*.log | head -4
  if [ -n "$la" ] && [ -n "$lc" ] && "$PY" -c "import sys; a, c = float('$la'), float('$lc'); sys.exit(0 if abs(a - c) <= 1e-3 * max(1.0, abs(a)) else 1)"; then
    stamp p12_pi_resume_ok; say "続きからの試験 OK(step 12 の loss 通し $la / 続き $lc)"
  else
    say "★ 続きからの試験が一致しない(通し '$la' / 続き '$lc')→ 学習は始めるが、止まると最初からになる前提で。ログ $T/*.log"
    cp "$T"/*.log "$P/" 2>/dev/null
  fi
  rm -rf "$T"
fi

# ★ 10/02 PI_END_BY(epoch 秒): その時刻までに学習が終わる step 数にする(ベンチの秒/step × 1.15、500 刻み)。
#   途中 ckpt は半分の位置に 1 つ。枠の残りで学習と評価の両方を済ませるため(続きからは同じセッション内だけのことがある)
if [ -n "${PI_END_BY:-}" ] && [ ! -f "$ST/p20_pi_$TAG" ]; then
  _sps=$(grep -o "ベンチ完了 [0-9.]*" "$P/pi_bench_$TAG.log" 2>/dev/null | tail -1 | awk '{print $2}')
  [ -n "$_sps" ] || _sps=$(grep -o "[0-9.]*秒/step" "$RUN/bench.txt" | tail -1 | tr -dc 0-9.)
  _left=$(( PI_END_BY - $(date +%s) - 240 ))
  _n=$("$PY" -c "print(max(0, int($_left / ($_sps * 1.15)) // 500 * 500))")
  [ "$_n" -lt 1000 ] && { say "★ 残り時間で 1,000 step も回らない(秒/step $_sps、残り ${_left} 秒)→ 学習しない"; rm -f "$ROOT/.train_pending"; exit 1; }
  [ "$_n" -lt "$PI_STEPS" ] && PI_STEPS=$_n
  PI_CKPTS=$(( PI_STEPS / 2 / 500 * 500 ))
  say "時間で決めた step: $PI_STEPS(秒/step $_sps、終わり $(date -d @$PI_END_BY '+%m/%d %H:%M')、途中 ckpt $PI_CKPTS)"
fi
# ===== 5) 学習(続きから)+ PI_CHECK_STEP の checkpoint を採点経路で 1 タスク =====
if [ ! -f "$ST/p20_pi_$TAG" ]; then
  say "5) 学習 full batch $B × $PI_STEPS step(ckpt $PI_CKPTS、確認 $PI_CHECK_STEP、再開点 $RESD)"
  ( cd "$KIT" && "$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --batch "$B" --steps "$PI_STEPS" \
      --ckpt-steps "$PI_CHECK_STEP,$PI_CKPTS" --resume-dir "$RESD" --save-full --out "$RUN" ) >> "$P/pi_train_$TAG.log" 2>&1 &
  TP=$!
  # 早めの確認: 最初の checkpoint が採点と同じ経路で読めて動くか(続きからのときは既にあれば飛ばす)
  if [ ! -f "$ST/p15_pi_check_$TAG" ]; then
    while kill -0 $TP 2>/dev/null && [ ! -f "$RUN/ckpt_$PI_CHECK_STEP/model.safetensors" ]; do sleep 30; done
    if [ -f "$RUN/ckpt_$PI_CHECK_STEP/model.safetensors" ]; then
      sleep 60   # 前処理設定の写しが終わるのを待つ
      head -1 "$KIT/work/evalcfg/t2_tasks.txt" > "$KIT/work/evalcfg/pi_probe_1.txt"
      _pp=$PI_EVAL_PAR; PI_EVAL_PAR=1; pi_eval "$RUN/ckpt_$PI_CHECK_STEP" "pi${TAG}_probe$PI_CHECK_STEP" pi_probe_1.txt "" 2; PI_EVAL_PAR=$_pp
      if [ -f "$ST/s60_t12_pi${TAG}_probe$PI_CHECK_STEP" ] && ! grep -q Traceback "$P/pi_srv_pi${TAG}_probe${PI_CHECK_STEP}_0.log"; then
        stamp "p15_pi_check_$TAG"; say "早めの確認 OK(step $PI_CHECK_STEP の checkpoint が採点経路で動いた)"
      else
        say "★ 早めの確認に失敗(サーバか評価が落ちた)→ 学習を止める。$P/pi_srv_pi${TAG}_probe${PI_CHECK_STEP}_0.log"
        kill $TP 2>/dev/null; rm -f "$ROOT/.train_pending"; exit 1
      fi
    fi
  fi
  wait $TP; rc=$?
  grep -E "★|保存" "$P/pi_train_$TAG.log" | tail -5
  [ $rc -eq 0 ] && [ -f "$RUN/checkpoint/model.safetensors" ] || { say "★ 学習が終わっていない(rc=$rc。止まる前の保存なら次の起動で続きから)"; rm -f "$ROOT/.train_pending"; exit 1; }
  stamp "p20_pi_$TAG"
fi
# ★ 10/02 最終 checkpoint(bf16 約 7GB)を HF の HF_MODELS_USER/parc2026-models pi/<TAG>/checkpoint へ(背景、評価と並行)。/work は枠切れで消える
if [ -f "$RUN/checkpoint/model.safetensors" ] && [ ! -f "$ST/hfup_pi_$TAG" ] && [ -s "$P/.hf_token_models" ]; then
  ( HF_TOKEN=$(cat "$P/.hf_token_models") "$VB/bin/python" - "$RUN/checkpoint" "pi/$TAG/checkpoint" <<'PY' && touch "$ST/hfup_pi_$TAG"
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2], repo_id="HF_MODELS_USER/parc2026-models", repo_type="dataset",
                      commit_message="pi full " + sys.argv[2])
print("  HF へ上げた:", sys.argv[2])
PY
  ) >> "$P/pi_hfup_$TAG.log" 2>&1 &
  HFUP=$!
fi
rm -f "$ROOT/.train_pending"

# ===== 6) 評価(t2・t1r・l90b)。final と PI_EVAL_CKPTS の途中 ckpt =====
for c in $PI_EVAL_CKPTS; do
  if [ "$c" = final ]; then ck=$RUN/checkpoint; nm=pi$TAG; else ck=$RUN/ckpt_$c; nm=pi${TAG}_c$c; fi
  [ -f "$ck/model.safetensors" ] || { echo "(ckpt $ck が無い)"; continue; }
  pi_eval "$ck" "${nm}_t2" t2_tasks.txt
  pi_eval "$ck" "${nm}_t1r" t1_ruler_tasks.txt
  pi_eval "$ck" "${nm}_l90b" l90b_tasks.txt "$KIT/work/evalcfg/tc_l90.json" 2
done
[ -n "${HFUP:-}" ] && wait "$HFUP"
command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push ) 9>"$ROOT/.push.lock"
say "PI_FULL_DONE"
