#!/bin/bash
# 2026-10-28 R3: π₀.₅ を T1/T2 の主軸にする 2 レーン(box、RTX PRO 6000 96GB)。設計は records/2026-10-28/r3_design.md。
# ユーザーの指示。
#   LANE=train: H1 = expert 面・batch 8 で π 自身の手本(+ 評価レーンが作ったデータ)を学習。ckpt は R3_CKPT_EVERY step ごと、HF へ退避。
#   LANE=eval : 止めずに回す。優先順 (1) 新しい ckpt の物差し (2) 基準点(π ベース) (3) H3 の練習データ(同じ場面 8 試行)。
#               (2)(3) は (1) が来たら次の区切りで (1) に譲る。作ったデータは $P/r3gen/<名前>/(~/data = S3 に push)。
# 前提: box_chain.sh のセル 1(kit・LIBERO-plus・assets 263)が済んでいる。トークンは ~/data/parc/.hf_token(main)・.hf_token_data2(HF_DATA2_USER)・
#       .hf_token_data(HF_DATA_USER)・.hf_token_models(HF_MODELS_USER)。
# 使い方(check.ipynb から Popen、別セッション。評価レーンは学習レーンの「準備済み」の印を待つ):
#   LANE=train TAG=r3pa bash /work/kit/oft_gpu/r3_pi.sh >> ~/data/parc/r3_train.log 2>&1
#   LANE=eval  TAG=r3pa bash /work/kit/oft_gpu/r3_pi.sh >> ~/data/parc/r3_eval.log 2>&1
# ★ 10/28 既定は「カテゴリごとに上限 R3_CAP まで全部」。最少カテゴリに揃える(--cap-min-excl)と π 産は Sensor Noise 数百本に縮み H1(学習量)と逆 → R3_CAP_MIN=1 のときだけ
# ノブ: R3_PORT0(評価サーバの先頭ポート、2 本目の評価レーンは 8470)R3_BASE_SETS(空 = π ベースの基準点を測らない)R3_CAP_MIN R3_HF_EVERY(HF へ退避する ckpt の間隔、既定 12000 + 最終) R3_SOURCES(配合の元、既定 π 産 3 プール) R3_CAP(カテゴリごとの上限) R3_STEPS R3_CKPT_EVERY R3_BATCH R3_LR R3_END_BY(epoch 秒)
#       R3_EVAL_SETS(既定 "t1r t2 t2colB") R3_EVAL_PAR(既定 3) R3_GEN_TASKS(1 回の練習のタスク数、既定 60) R3_GEN_EPS(既定 8)
#       R3_GEN_POOLS(学習に足す評価レーン産のプール名、空白区切り。次のレッグで使う)
#       R3_GEN_INIT_OFF(練習の初期状態の開始番号、既定 8) R3_RULER_INIT_MIN(make_mix --ruler-init-min、既定 8。-1 で物差しの課題を丸ごと除く旧挙動)
#       R3_SOURCES=none(π 産プールを使わない) R3_NO_GEN=1(練習データを作らない) 物差し memE/memU/memF(暗記の密度テスト、r3mem_select.py)
#       R3_JERK_DROP(make_mix --jerk-drop。省略時は make_mix の既定 0.25 = 基タスクごとに jerk 上位 25% を落とす。r3mem は 0: 選んだ 200 課題を全部学習)
# ★ 10/29 ユーザーの指示: 物差しのために課題を学習から抜かない(T3 の 10/07・10/19 と同じ方針)。物差し(t1r・t2 は seed 200・init 0〜3)と
#   重ならないよう、練習は物差しの課題も含めて init 8 番目から集め、配合は物差しの課題を init 8 以上で集めたファイルだけ採る。
#   これで t1r / t2 は「学習した課題・初めて見る初期状態」の物差しになる(collect_dpo の init は seed で変わらない: init[init_off + ep])
set -uo pipefail
export ROOT=${ROOT:-/work}
LANE=${LANE:?LANE=train|eval}
KIT=${KIT:-$ROOT/kit}; LP=${LP:-$ROOT/LIBERO-plus}; W=$ROOT/pi; P=${P:-$HOME/data/parc}; ST=$P/stamps; RES=$P/results
VENV=${VENV:-$HOME/venv_pi}; PY=$VENV/bin/python; VB=$W/vb
TAG=${TAG:-r3pa}; RUN=$W/runs/pi_$TAG; GEN=$P/r3gen
R3_SOURCES=${R3_SOURCES:-pool_mac_t12_pi pool_mac_t12_pi_rb pool_pi05}
[ "$R3_SOURCES" = none ] && R3_SOURCES=""   # ★ 10/29 r3mem: π 産プールを使わず R3_GEN_POOLS(r3gen の下)だけで学習する
R3_CAP=${R3_CAP:-3000}; R3_STEPS=${R3_STEPS:-60000}; R3_CKPT_EVERY=${R3_CKPT_EVERY:-4000}; R3_BATCH=${R3_BATCH:-8}; R3_LR=${R3_LR:-2.5e-5}; R3_HF_EVERY=${R3_HF_EVERY:-12000}
# ★ 10/28 R3_L90_SHARE(既定 0): make_mix の --l90-share。指定なし(None)だと LIBERO-90 が基タスクごとに同じ枠を取り、人手再生 8 プールを足した r3pb の配合で
#   L90 が 46%・π 自身が 12,420→5,769(RIS 3000→258)になっていた(起動前に見つけて 0 で作り直し)。採点の T1/T2 例題は LIBERO-plus のみ
R3_L90_SHARE=${R3_L90_SHARE:-0}
# ★ 10/28 R3_CATS: 配合のカテゴリ(make_mix --cats)。Track 特化(ユーザーの指示)は
#   T1 = 'Background Textures,Light Conditions'、T2 = 'Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'(公式例題 compe/t1・t2 の TASKS.csv)
R3_CATS=${R3_CATS:-Background Textures,Light Conditions,Objects Layout,Robot Initial States,Sensor Noise,Camera Viewpoints,Language Instructions}
R3_EVAL_SETS=${R3_EVAL_SETS:-t1r t2 t2colB}; R3_EVAL_PAR=${R3_EVAL_PAR:-3}; R3_GEN_TASKS=${R3_GEN_TASKS:-60}; R3_GEN_EPS=${R3_GEN_EPS:-8}
R3_GEN_INIT_OFF=${R3_GEN_INIT_OFF:-8}; R3_RULER_INIT_MIN=${R3_RULER_INIT_MIN:-8}; R3_SEEN_INIT_OFF=${R3_SEEN_INIT_OFF:-40}
mkdir -p "$W" "$P" "$ST" "$RES" "$GEN" "$ROOT/dl" "$ROOT/hf" "$RUN"
export HF_HUB_CACHE=$ROOT/hf HF_HOME=$ROOT/hf
say() { echo -e "\n########## $(date '+%m/%d %H:%M') r3_pi[$LANE/$TAG]: $* ##########"; }
stamp() { touch "$ST/$1"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
tok() { cat "$P/$1" 2>/dev/null; }
[ -n "$(tok .hf_token)" ] || { say "★ HF トークン(main)が無い($P/.hf_token)"; exit 1; }
[ -f "$LP/libero/libero/__init__.py" ] || { say "★ LIBERO-plus が無い($LP、box_chain のセル 1 が先)"; exit 1; }
_ns=$(ls "$LP/libero/libero/assets/scenes" 2>/dev/null | wc -l)
[ "$_ns" -ge 263 ] || { say "★ assets のシーンが $_ns(263 必要)→ bash ~/assets_fix2.sh"; exit 1; }
# ★ 10/30 2 レーンが同時に作ると片方が「File exists」で止まり、huggingface_hub の入っていない vb で π 同梱物の取得に失敗した(r3mem の初回)
#   → flock で直列にし、「ある」ではなく「import できる」で判定する
( flock -w 600 9; "$VB/bin/python" -c "import huggingface_hub, zstandard" 2>/dev/null \
  || { python3 -m venv "$VB" && "$VB/bin/pip" install -q --upgrade pip huggingface_hub zstandard; } ) 9>"$W/.vb.lock"

# ===== 準備(学習レーンだけが行い、印 p00_r3_prep を付ける。評価レーンは印を待つ)=====
link_tokenizer() {   # ★ 10/02 HF_HUB_CACHE を $ROOT/hf に向けると同梱のトークナイザが見えない → 繋ぐ
  local t=models--google--paligemma-3b-pt-224 s
  for s in "$KIT/finals_pi/model_weights/hf_cache/$t" "$KIT/finals_pi/model_weights/hf_cache/hub/$t"; do
    [ -d "$s/snapshots" ] && { [ -e "$ROOT/hf/$t" ] || ln -sfn "$s" "$ROOT/hf/$t"; return 0; }
  done
  return 1
}
fetch_tar() {  # fetch_tar <repo> <repo内パス> <展開先>
  local f
  f=$(HF_TOKEN=$(tok .hf_token) "$VB/bin/python" - "$1" "$2" <<'PY'
import sys, os
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2], repo_type="dataset", local_dir=os.environ.get("ROOT", "/work") + "/dl"))
PY
) || return 1
  mkdir -p "$3"; tar --zstd --no-same-owner -xf "$f" -C "$3" || return 1; rm -f "$f"
}
POL=$KIT/finals_pi/model_weights/policy
# ★ 10/29 印は ~/data(S3)に残るが /work は起動ごとに空 → 印があっても重み・同梱物が無ければ準備し直す(10/28 の印で次のセッションが準備を飛ばす)
if [ "$LANE" = train ] && { [ ! -f "$ST/p00_r3_prep" ] || [ ! -f "$POL/model.safetensors" ] || [ ! -f "$KIT/finals_pi/policy_server.py" ]; }; then
  if [ ! -f "$POL/config.json" ] || [ ! -f "$KIT/finals_pi/policy_server.py" ] || [ ! -f "$KIT/work/pool_labels.csv" ]; then
    say "π 同梱物"; fetch_tar katsukiono/parc2026-box pi_pod/pi_box_kit.tar.zst "$KIT" || { say "★ π 同梱物の取得失敗"; exit 1; }
  fi
  if [ ! -f "$VENV/pi_ok" ]; then
    say "venv_pi(約 15 分)"
    [ -x "$PY" ] || { (command -v python3.10 >/dev/null && python3.10 -m venv "$VENV") || python3 -m venv "$VENV"; }
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 || "$VENV/bin/pip" install -q torch==2.11.0 torchvision==0.26.0
    grep -viE "^(torch|torchvision)" "$KIT/finals_pi/requirements.txt" > "$W/req_pi.txt"
    "$VENV/bin/pip" install -q -r "$W/req_pi.txt" || { say "★ finals_pi requirements 失敗"; exit 1; }
    "$VENV/bin/pip" install -q mujoco==3.7.0 robosuite==1.4.0 termcolor numpy==1.26.4 "gym==0.25.2" bddl==3.6.0 scikit-image scipy matplotlib easydict "imageio[ffmpeg]" thop future hydra-core
    "$VENV/bin/pip" install -q -e "$LP" 2>/dev/null || say "(libero editable install 失敗 → PYTHONPATH で使う)"
    "$VENV/bin/pip" install -q "opencv-python-headless==4.11.0.86"
    "$VENV/bin/pip" install -q Wand || say "(Wand 失敗: 動きぶれのタスクが測れない)"
    PYTHONPATH="$LP:$KIT" "$PY" -c "import torch, transformers, mujoco, robosuite, numpy, libero; assert torch.cuda.is_available(), 'CUDA が見えない'; print('  torch', torch.__version__, torch.cuda.get_device_name(0), '| numpy', numpy.__version__)" || exit 1
    touch "$VENV/pi_ok"
  fi
  if [ ! -f "$POL/model.safetensors" ]; then
    say "重み(公開ハブ lerobot/pi05_libero_finetuned_v044 = 手元の「素」と同一)"
    "$VB/bin/python" - "$POL" <<'PY' || exit 1
import sys, os, shutil
from huggingface_hub import hf_hub_download
f = hf_hub_download("lerobot/pi05_libero_finetuned_v044", "model.safetensors", local_dir=os.environ.get("ROOT", "/work") + "/dl/v044")
shutil.move(f, sys.argv[1] + "/model.safetensors"); print("  model.safetensors →", sys.argv[1])
PY
  fi
  link_tokenizer || { say "★ PaliGemma のトークナイザが同梱物に無い"; exit 1; }
  stamp p00_r3_prep; say "準備済み"
fi
if [ "$LANE" = eval ]; then
  for _ in $(seq 1 360); do [ -f "$ST/p00_r3_prep" ] && [ -f "$POL/model.safetensors" ] && break; sleep 20; done
  [ -f "$ST/p00_r3_prep" ] && [ -f "$POL/model.safetensors" ] || { say "★ 学習レーンの準備が 2h 終わらない"; exit 1; }
  link_tokenizer || true
fi
mkdir -p "$HOME/dev"; [ -e "$HOME/dev/PARC2026_pre" ] || ln -sfn "$KIT" "$HOME/dev/PARC2026_pre"; [ -e "$HOME/dev/LIBERO-plus" ] || ln -sfn "$LP" "$HOME/dev/LIBERO-plus"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd "$KIT"

# ===== サーバと収集(採点と同じ policy_server 経路。配線は既定 = env を渡さない)=====
srv_dir() {  # srv_dir <k> <ckpt dir>
  local d=$W/srv_${LANE}_${TAG}_$1
  rm -rf "$d"; mkdir -p "$d/model_weights"
  cp "$KIT/finals_pi/policy_server.py" "$d/"; ln -s "$KIT/finals_pi/vendor" "$d/vendor"; ln -s "$2" "$d/model_weights/policy"
  ln -s "$KIT/finals_pi/model_weights/hf_cache" "$d/model_weights/hf_cache"   # 提出物と同じ置き場(pi_chain.sh と同じ)
  echo "$d"
}
# run_par <ckpt> <名前> <タスク一覧> <ep 数> <出力> <EVAL=1|0> <seed0> [init の開始番号、既定 0]: 並列 R3_EVAL_PAR 本(サーバ 1 本 + 収集 1 本の組)
run_par() {
  local ck=$1 name=$2 tf=$3 eps=$4 out=$5 ev=$6 s0=$7 io=${8:-0} par=$R3_EVAL_PAR k pids=() srvs=()
  mkdir -p "$out" "$W/shard"
  rm -f "$W/shard/${name}_"*.txt
  awk -v n="$par" -v d="$W/shard/${name}_" '{ print > (d (NR-1) % n ".txt") }' "$tf"
  for k in $(seq 0 $((par - 1))); do   # ★ サーバは採点と同じく env なし(HF_HUB_CACHE も外し、同梱の hf_cache を読ませる)
    local sd; sd=$(srv_dir "$k" "$ck")
    env -u HF_HUB_CACHE -u HF_HOME "$PY" "$sd/policy_server.py" --port $((${R3_PORT0:-8460} + k)) > "$P/r3srv_${name}_$k.log" 2>&1 & srvs+=($!)
  done
  for k in $(seq 0 $((par - 1))); do
    for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((${R3_PORT0:-8460} + k))/health" && break; grep -q Traceback "$P/r3srv_${name}_$k.log" && break; sleep 5; done
    [ -s "$W/shard/${name}_$k.txt" ] || continue
    local evenv=(); [ "$ev" = 1 ] && evenv=(PARC_EVAL=1)
    env "${evenv[@]}" PARC_POLICY_URL="http://127.0.0.1:$((${R3_PORT0:-8460} + k))" PARC_POLICY_PROTO=official PARC_SEED0="$s0" PARC_INIT_OFF="$io" PARC_TASKS_LENIENT=1 \
        PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$W/shard/${name}_$k.txt" PARC_OUT="$out" PARC_MODEL_PATH="$ck" \
        PARC_T1_TASKS_CSV="$W/t1csv_${name}_$k.csv" \
        "$PY" "$KIT/work/collect_dpo.py" "$eps" "$(grep -c . "$W/shard/${name}_$k.txt")" > "$P/r3col_${name}.log.$k" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for s in "${srvs[@]}"; do kill "$s" 2>/dev/null; wait "$s" 2>/dev/null; done
  local nt got; nt=$(grep -c . "$tf"); got=$(ls "$out" 2>/dev/null | grep -c npz)
  echo "  $name: $got / $nt タスク"
  [ "$got" -ge $((nt * 95 / 100)) ]   # ★ evaluate.sh の rc=0 の嘘と同じ: 件数で判定する
}
# ★ 10/29 seen_<TAG> = 学習した課題の物差し(r3_seen_ruler.py が <TAG> の配合から作り $P/seen_<TAG>.txt に残す)。init は R3_SEEN_INIT_OFF から 4 個
ruler() { case $1 in t1r) echo "$KIT/work/evalcfg/t1_ruler_tasks.txt";; t2) echo "$KIT/work/evalcfg/t2_tasks.txt";; t2colB) echo "$KIT/work/evalcfg/t2colB_tasks.txt";;
  l90b) echo "$KIT/work/evalcfg/l90b_tasks.txt";; seen_*) echo "$P/$1.txt";; mem[EUFT]) echo "$P/${TAG}_$1.txt";; mem[SNMRABGHVW]) echo "$P/${TAG}_memE.txt";; esac; }
# ★ 10/29 mem<E|U|F> = 暗記の密度テスト(oft_gpu/r3mem_select.py が $P/<TAG>_mem*.txt を作る)。E = 学習した課題・U = 学習していない課題を
#   採点と同じ init 0・seed 42 で 1 本、F = 学習した課題の init 40・41(seed 82・83)。π ベースの基準点は TAG ごと(pibase_<TAG>)
# ★ 10/30 覚えた成功の頑健さ(records/2026-10-30/r3x.md): S/N/M は memE と同じ課題・init 0 で、S = seed 43、N = 観測ノイズ σ 0.01、
#   M = σ 0.003(seed 42。collect_dpo の PARC_OBS_SIGMA = 採点の apply_observation_noise と同じ形)
#   R/A/B も memE と同じ課題・init 0・seed 42 で、π サーバの後処理だけ変える: R = RTC(PARC_RTC=1)、A = EMA 0.5、B = チャンク境界のブレンド 5 step
#   G = 初期ノイズを定数に固定(PARC_GOLDEN=0。seed が効かなくなり、採点機の乱数列の違いを消せる)、H = G + 観測ノイズ σ 0.003
#   V/W = seed 44 / 45(S と合わせて seed 42〜45 の 4 本で、seed の運を均した上積みを見る)
#   T = $P/<TAG>_memT.txt の課題(10/30: T2 の穴)を init 0・seed 42 で 1 本 = π ベースの成功をそのまま手本に(穴埋めの作り手を増やす)
eval_ck() {  # eval_ck <ckpt dir> <名前> <物差し>: 選ぶ用(seed 200・init 先頭、seen は R3_SEEN_INIT_OFF から)。確かめ用は別(事前に書いた判定で 1 回だけ、手で起こす)
  local tf io=0 eps=4 s0=200; tf=$(ruler "$3")
  [ -f "$ST/r3e_${2}_$3" ] && return 0
  case $3 in seen_*) io=$R3_SEEN_INIT_OFF;; memE|memU|memN|memM|memR|memA|memB|memG|memH|memT) eps=1; s0=42;; memS) eps=1; s0=43;; memV) eps=1; s0=44;; memW) eps=1; s0=45;; memF) eps=2; s0=82; io=40;; esac
  unset PARC_OBS_SIGMA PARC_RTC PARC_EMA PARC_BLEND PARC_GOLDEN   # サーバは評価レーンの env を受け継ぐ → 物差しごとに立て直す
  case $3 in memN) export PARC_OBS_SIGMA=0.01;; memM) export PARC_OBS_SIGMA=0.003;; memR) export PARC_RTC=1;; memA) export PARC_EMA=0.5;; memB) export PARC_BLEND=5;; memG) export PARC_GOLDEN=0;; memH) export PARC_GOLDEN=0 PARC_OBS_SIGMA=0.003;; esac
  [ -s "$tf" ] || { say "★ 物差し $3 の一覧が無い($tf)→ 飛ばす"; stamp "r3e_${2}_$3"; echo "skip(一覧なし)" > "$ST/r3e_${2}_$3"; return 0; }
  say "評価 ${2} × $3"
  if run_par "$1" "${2}_$3" "$tf" "$eps" "$P/evalpart/r3_${2}_$3" 1 "$s0" "$io"; then
    rm -rf "$RES/r3_${2}_$3"; cp -r "$P/evalpart/r3_${2}_$3" "$RES/r3_${2}_$3"; touch "$RES/r3_${2}_$3/DONE"; stamp "r3e_${2}_$3"
    "$PY" - "$RES/r3_${2}_$3" <<'PY' || true
import sys, glob, numpy as np, json
s = n = c = 0
for f in glob.glob(sys.argv[1] + "/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    for e in m.get("episodes", []):
        n += 1; s += bool(e.get("success")); c += bool(e.get("collided"))
print(f"  成功 {s}/{n}  衝突 {c}")
PY
  else echo "★ ${2}_$3 は欠けが多い → 印を付けない(次の周で続きから)"; fi
}

# ===================================================================== 学習レーン
if [ "$LANE" = train ]; then
  # --- データ: π 産プールを HF から(HF_DATA2_USER = data2 / HF_DATA_USER = data)+ 評価レーン産 → make_mix(均等、カテゴリ上限 R3_CAP)---
  POOLS=$ROOT/pools_r3; mkdir -p "$POOLS"
  for pl in $R3_SOURCES; do
    [ "$(ls "$POOLS/$pl" 2>/dev/null | wc -l)" -ge 50 ] && continue
    case $pl in pool_pi05|pool_t2boost|pool_rp_pi_*|pool_kick_*) repo=HF_DATA_USER/parc2026-data; tk=.hf_token_data;; *) repo=HF_DATA2_USER/parc2026-data2; tk=.hf_token_data2;; esac
    say "データ $pl($repo)"
    HF_TOKEN=$(tok $tk) "$VB/bin/python" - "$repo" "$pl" "$POOLS" <<'PY' || { say "★ $pl の取得失敗"; exit 1; }
import sys, os
from huggingface_hub import snapshot_download
repo, pl, dst = sys.argv[1:4]
p = snapshot_download(repo, repo_type="dataset", allow_patterns=[pl + "/*.npz"], local_dir=dst + "/_dl", max_workers=16)
os.rename(os.path.join(p, pl), os.path.join(dst, pl)); print("  取得", pl, len(os.listdir(os.path.join(dst, pl))))
PY
  done
  SRC=""; for pl in $R3_SOURCES; do SRC="$SRC,$POOLS/$pl"; done
  for g in ${R3_GEN_POOLS:-}; do [ -d "$GEN/$g" ] && SRC="$SRC,$GEN/$g" || say "(評価レーン産 $g が無い → 飛ばす)"; done
  MIX=$ROOT/mix_r3_$TAG
  if [ ! -f "$MIX/GROUPS.json" ]; then
    say "make_mix(カテゴリ上限 $R3_CAP${R3_CAP_MIN:+、最少カテゴリに揃える}、元 ${SRC#,})"
    "$PY" "$KIT/oft_gpu/make_mix.py" --leg bal --cap "$R3_CAP" --max-dup 1 --task-cap 0 \
      --cats "$R3_CATS" \
      ${R3_CAP_MIN:+--cap-min-excl "Language Instructions"} ${R3_JERK_DROP:+--jerk-drop "$R3_JERK_DROP"} --l90-share "$R3_L90_SHARE" --ruler-init-min "$R3_RULER_INIT_MIN" --sources "${SRC#,}" --jerk-cache "$W/jerk_cache.json" --tc "$KIT/work/evalcfg/tc.json" \
      --out "$MIX" --meta-out "$W/mix_meta_$TAG.json" > "$P/r3_mix_$TAG.log" 2>&1 || { say "★ make_mix 失敗"; tail -20 "$P/r3_mix_$TAG.log"; exit 1; }
    cp "$MIX/MIX.md" "$P/r3_mix_$TAG.md" 2>/dev/null; cat "$MIX/GROUPS.json"; echo
  fi
  hf_up() {  # hf_up <ckpt dir> <step>: HF_MODELS_USER pi/r3/<TAG>/ckpt_N へ(★ 1 本 7.5GB・私設 100GB 枠に 10/28 時点 31.9GB → 全 ckpt は上げない)
    [ -s "$P/.hf_token_models" ] || return 0
    ( HF_TOKEN=$(tok .hf_token_models) "$VB/bin/python" -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='$1', path_in_repo='pi/r3/$TAG/ckpt_$2', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset', commit_message='r3 $TAG ckpt $2')" >> "$P/r3_hfup.log" 2>&1 & )
  }
  # ★ 11/01 R3_POLICY_INIT: 学習の出発点だけを差し替える(r3t2m2 = r3t2m 200k の最終から続ける)。準備の確かめ・評価の基準(pibase)は素の π のまま
  COMMON=(--policy "${R3_POLICY_INIT:-$POL}" --data "$MIX" --labels "$KIT/work/pool_labels.csv" --holdout 0 --holdout-file "$W/holdout_none.txt"
          --device cuda --suffix-dtype fp32 --lr "$R3_LR" --surface expert --k-noise 1)
  # --- 20 step のベンチ(★ ベンチの秒/step は本番より遅く出る(10/02 2.81 vs 2.0)。step 数は時間でなく R3_STEPS で決め、時間は R3_END_BY で切る)---
  if [ ! -s "$RUN/bench.txt" ]; then
    B=$R3_BATCH
    while [ "$B" -ge 1 ]; do
      say "ベンチ expert batch $B(20 step)"
      "$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --batch "$B" --bench 20 --out "$RUN/bench" > "$P/r3_bench_$TAG.log" 2>&1
      grep -q "ベンチ完了" "$P/r3_bench_$TAG.log" && { { echo "BATCH=$B"; grep -E "秒/step|本/秒|学習対象|成功 " "$P/r3_bench_$TAG.log"; } > "$RUN/bench.txt"; break; }
      grep -E "OutOfMemory|Traceback|Error" "$P/r3_bench_$TAG.log" | tail -3
      grep -q -E "OutOfMemory|out of memory" "$P/r3_bench_$TAG.log" || { say "★ ベンチが OOM 以外で落ちた → 止める($P/r3_bench_$TAG.log)"; exit 1; }
      B=$((B / 2))
    done
    [ -s "$RUN/bench.txt" ] || { say "★ ベンチ全滅"; exit 1; }
  fi
  cat "$RUN/bench.txt"; B=$(grep "^BATCH=" "$RUN/bench.txt" | cut -d= -f2)
  [ "$B" -lt 8 ] && say "★ batch $B(8 に乗らない)。T3 の前例は batch 8 で伸びた → 学習量の比較では batch を明記"
  CK=""; for s in $(seq "$R3_CKPT_EVERY" "$R3_CKPT_EVERY" $((R3_STEPS - 1))); do CK="$CK,$s"; done
  if [ ! -f "$ST/p20_r3_$TAG" ]; then
    say "学習 expert batch $B × $R3_STEPS step(ckpt 毎 $R3_CKPT_EVERY、再開点 $P/resume_r3/$TAG)"
    mkdir -p "$P/resume_r3"
    # ★ 10/29 R3_END_BY があれば再開点を書いたら抜ける(PARC_EXIT_AFTER_SAVE)。抜けないと学習は合図のたびに再開点を書いて回り続け、
    #   このレーンの最後の data-push が box の停止まで来ない(10/28 は 17:27 の合図から 15 分、手で止めて push)。ユーザーの指示
    ( cd "$KIT" && PARC_EXIT_AFTER_SAVE=${R3_END_BY:+1} "$PY" work/train_sft_pi05_fast.py "${COMMON[@]}" --batch "$B" --steps "$R3_STEPS" \
        --ckpt-steps "${CK#,}" --resume-dir "$P/resume_r3/$TAG" --save-full --out "$RUN" ) >> "$P/r3_train_$TAG.log" 2>&1 &
    TP=$!
    # ckpt ができたら HF(HF_MODELS_USER pi/r3/<TAG>/ckpt_N)へ退避し、評価レーンへ渡す印を付ける。R3_END_BY を過ぎたら保存の合図
    while kill -0 $TP 2>/dev/null; do
      for d in "$RUN"/ckpt_*; do
        [ -f "$d/model.safetensors" ] || continue; n=${d##*_}
        [ -f "$ST/r3ck_${TAG}_$n" ] && continue
        sleep 60; stamp "r3ck_${TAG}_$n"; say "ckpt $n → 評価レーンへ"
        [ $((n % R3_HF_EVERY)) -eq 0 ] && hf_up "$d" "$n"
      done
      [ -n "${R3_END_BY:-}" ] && [ "$(date +%s)" -ge "$R3_END_BY" ] && [ ! -f "$ROOT/.save_now" ] && { say "R3_END_BY → 再開点を書いて止める"; touch "$ROOT/.save_now"; }
      sleep 60
    done
    wait $TP; rc=$?
    [ $rc -eq 0 ] && [ -f "$RUN/checkpoint/model.safetensors" ] && { stamp "p20_r3_$TAG"; ln -sfn "$RUN/checkpoint" "$RUN/ckpt_$R3_STEPS"; stamp "r3ck_${TAG}_$R3_STEPS"; hf_up "$RUN/checkpoint" "$R3_STEPS"; say "学習完了"; } \
      || say "★ 学習が終わっていない(rc=$rc。保存の合図なら次の起動で続きから)"
  fi
  command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push ) 9>"$ROOT/.push.lock"
  say "R3_TRAIN_DONE"; exit 0
fi

# ===================================================================== 評価レーン(止めない)
# 練習用のタスク: tc.json の T1/T2 全カテゴリから、カテゴリ均等に毎回別の切り出し
# ★ 10/29 物差し(t1r・t2・t2colB)の課題も含める(10/28 版は除いていた)。物差しと重ならないのは課題でなく初期状態(R3_GEN_INIT_OFF)
gen_tasks() {  # gen_tasks <回> <出力>
  "$PY" - "$KIT/work/evalcfg" "$1" "$R3_GEN_TASKS" "$2" <<'PY'
import sys, json, random
d, k, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
tc = json.load(open(d + "/tc.json"))
by = {}
for suite, rows in tc.items():
    for r in rows:
        by.setdefault(r["category"], []).append(r["name"])
rng = random.Random(20261028); per = max(1, n // len(by)); pick = []
for c in sorted(by):
    xs = sorted(by[c]); rng.shuffle(xs); pick += xs[(k * per) % len(xs):][:per]
open(out, "w").write("\n".join(pick) + "\n"); print(f"  練習 {len(pick)} タスク(回 {k}、{len(by)} カテゴリ)")
PY
}
latest_ck() { local n best=""; for f in "$ST"/r3ck_${TAG}_*; do [ -e "$f" ] || continue; n=${f##*_}; [ -z "$best" ] || [ "$n" -gt "$best" ] && best=$n; done; echo "$best"; }
DEADLINE=${R3_EVAL_UNTIL:-$(( $(date +%s) + 11 * 3600 + 1800 ))}   # 1 セッション 12h の手前で抜ける
round=$(ls "$GEN" 2>/dev/null | grep -c "^h3_")
# ★ 10/29 seen_<TAG> の物差しは、<TAG> の配合ができるのを待って 1 回だけ作る($P に残すので次のセッションも同じ一覧)。
#   カテゴリと本数は R3_SEEN_PER('Background Textures=70,Light Conditions=20' など。省略時は配合にあるカテゴリで R3_SEEN_N を均等)
for s in $R3_EVAL_SETS ${R3_BASE_SETS-}; do
  case $s in seen_*) ;; *) continue;; esac
  [ -s "$P/$s.txt" ] && continue
  t=${s#seen_}; mx=$ROOT/mix_r3_$t
  for _ in $(seq 1 180); do [ -f "$mx/GROUPS.json" ] && [ -s "$W/mix_meta_$t.json" ] && break; sleep 20; done
  say "物差し $s を作る(配合 $mx の課題 × init $R3_SEEN_INIT_OFF〜)"
  "$PY" "$KIT/oft_gpu/r3_seen_ruler.py" "$mx" "$W/mix_meta_$t.json" --cats "${R3_SEEN_CATS:-$R3_CATS}" ${R3_SEEN_PER:+--per "$R3_SEEN_PER"} \
    --n "${R3_SEEN_N:-90}" --init-off "$R3_SEEN_INIT_OFF" --eps 4 --out "$P/$s.txt" || say "★ 物差し $s を作れない(評価では飛ばす)"
done
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  did=0
  # (1) 新しい ckpt を物差しで(古い順)
  for f in $(ls "$ST" | grep "^r3ck_${TAG}_" | sort -t_ -k3 -n); do
    n=${f##*_}; ck=$RUN/ckpt_$n; [ -f "$ck/model.safetensors" ] || continue
    for s in $R3_EVAL_SETS; do [ -f "$ST/r3e_${TAG}c${n}_$s" ] || { eval_ck "$ck" "${TAG}c$n" "$s"; did=1; break 2; }; done
  done
  [ $did = 1 ] && continue
  # (2) 基準点(π ベース、初回だけ)
  # ★ 10/28 l90b は外した: collect_dpo は tc.json(T1/T2)に無いタスクを黙って落とすので l90b は 0 タスク → 空の t1csv で
  #   libero_t1 の登録に失敗し 0/112、印を付けずに次の周でまた同じ評価(30 秒ごとの空回り)。(3) の練習データに一度も進めなかった
  for s in ${R3_BASE_SETS-$R3_EVAL_SETS}; do bn=pibase; case $s in mem*) bn=pibase_$TAG;; esac
    [ -f "$ST/r3e_${bn}_$s" ] || { eval_ck "$POL" "$bn" "$s"; did=1; break; }; done
  [ $did = 1 ] && continue
  [ "${R3_NO_GEN:-0}" = 1 ] && { sleep 300; continue; }   # ★ 10/29 r3mem: 練習データは作らない(学習に GPU を空ける)
  # (3) H3 の練習データ: 最新の ckpt(無ければベース)で、練習用タスクを 8 試行ずつ(成功と失敗の混ざった組を作る)
  # ★ 1 ep 約 3MB(JPEG)→ 1 回 480 ep で約 1.4GB。~/data は 100GiB なので空きが R3_GEN_MIN_GB(既定 20)を切ったら作らない
  _free=$(df -BG --output=avail "$P" 2>/dev/null | tail -1 | tr -dc 0-9)
  if [ -n "$_free" ] && [ "$_free" -lt "${R3_GEN_MIN_GB:-20}" ]; then say "★ ~/data の空き ${_free}GB → 練習データは作らない(評価だけ待つ)"; sleep 600; continue; fi
  n=$(latest_ck); if [ -n "$n" ]; then ck=$RUN/ckpt_$n; nm=${TAG}c$n; else ck=$POL; nm=pibase; fi
  gen_tasks "$round" "$W/gen_$round.txt"
  say "練習 h3_${nm}_r$round($R3_GEN_TASKS タスク × $R3_GEN_EPS 試行、init $R3_GEN_INIT_OFF 番目から)"
  if run_par "$ck" "h3_${nm}_r$round" "$W/gen_$round.txt" "$R3_GEN_EPS" "$GEN/h3_${nm}_r$round" 0 $((1000 + round * 10)) "$R3_GEN_INIT_OFF"; then
    echo "{\"round\": $round, \"policy\": \"$nm\", \"tasks\": \"$W/gen_$round.txt\", \"eps\": $R3_GEN_EPS, \"init_off\": $R3_GEN_INIT_OFF}" > "$GEN/h3_${nm}_r$round/GEN.json"
  fi
  round=$((round + 1))
  command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push ) 9>"$ROOT/.push.lock"
done
say "R3_EVAL_LANE_END(時間)"
