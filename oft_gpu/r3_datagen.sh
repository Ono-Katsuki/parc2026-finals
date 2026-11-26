#!/bin/bash
# 2026-10-29 R3 データ作りレーン(box、RTX PRO 6000 96GB)。記録 records/2026-10-29/r3_datagen.md
# ユーザーの指示
#   作り手: R1 の OFT(公開ベース + f5rep ckpt_27000)+ 平均化(finals_te = LB で T1 0.691 / T2 0.684 の版。毎 step 推論・重なった予測を
#           exp(-0.01 i) で平均・回転 EMA 0.5)。★ dg_te_server.py は finals_te から 45 分の時間の安全弁を外しただけ(外さないと後半が平均化なしになる)
#   課題: tc.json の T1(背景・照明 2,218)→ T2(RIS・ノイズ・カメラ・物体配置 6,275)。Track の中は固定の乱数で並べ替える(途中で切れてもカテゴリが偏らない)。
#         物差しや旧評価セットの課題も外さない(PARC_EVAL=1。方針「出題を予測できるなら過学習」)
#   init: 公式の組(ep i = init i・seed 42+i)。パス k で init k・seed 42+k を 1 課題 1 本。k=0 が最終評価と同じ(init 0・seed 42)
#   出力: $P/r3gen/dgte_i<k>/(collect_dpo の npz。成功も失敗も保存、1 本 約 3MB)。DG_PUSH_MIN 分ごとに data-push(--delete なし)
#   並列: サーバ 1 本 + 収集 1 本の組を DG_N 組(既定は GPU の空きと RAM から決める、上限 DG_NMAX)
# 使い方: launch_r3dg.sh から(DG_END_BY = 止める時刻の epoch 秒)。印: $ST/r3dg_setup・$ST/r3dg_i<k>(パス完了)・R3DG_DONE(ログ)
set -uo pipefail
ROOT=${ROOT:-/work}; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; P=${P:-$HOME/data/parc}; ST=$P/stamps; GEN=$P/r3gen
VENV=${VENV:-$HOME/venv_parc}; PY=$VENV/bin/python; VENDOR=$KIT/finals_sub/vendor
W=$ROOT/dg; PORT0=${DG_PORT0:-8500}; END=${DG_END_BY:?DG_END_BY(止める時刻の epoch 秒)が要る}
DG_PASSES=${DG_PASSES:-0 1 2 3}; DG_PUSH_MIN=${DG_PUSH_MIN:-45}; DG_MIN_FREE_GB=${DG_MIN_FREE_GB:-8}; DG_NMAX=${DG_NMAX:-5}
DG_TRACKS=${DG_TRACKS:-T1 T2}
# ★ 10/30 穴埋め(records/2026-10-30/r3x.md の 2): 作り手・課題・出力名を差し替えられる(既定は 10/29 と同じ)
#   DG_GEN: 出力 $GEN/<DG_GEN>_i<k>(既定 dgte)。DG_SERVER: サーバの元(既定 dg_te_server.py。finals_te/gvss/gvp1 は時間の安全弁を外して写す)
#   DG_ADAPTER: katsukiono/parc2026-box の runs/<leg>/ckpt_N を公開ベースに焼く(既定 runs/f5rep/ckpt_27000 = R1)。DG_MODEL_ID: meta の名前
#   DG_TASKS: 課題の一覧ファイル(あれば DG_TRACKS より優先。OFT 平均化が失敗した課題だけを別の作り手で回す等)
DG_GEN=${DG_GEN:-dgte}; DG_SERVER=${DG_SERVER:-$KIT/oft_gpu/dg_te_server.py}; DG_ADAPTER=${DG_ADAPTER:-runs/f5rep/ckpt_27000}
DG_MODEL_ID=${DG_MODEL_ID:-r1_f5rep27k_te1}; DG_TASKS=${DG_TASKS:-}
DG_TC=${DG_TC:-$KIT/work/evalcfg/tc.json}   # ★ 10/30 課題表(LIBERO-90 の変種は work/evalcfg/tc_l90.json)
STP=r3dg; LOGP=dg_col; [ "$DG_GEN" = dgte ] || { STP=r3dg_$DG_GEN; LOGP=dg_col_$DG_GEN; }   # パス完了の印 $ST/<STP>_i<k>・収集のログ $P/<LOGP>_i<k>_<組>.log
BASE_REPO=Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata
mkdir -p "$W" "$P" "$ST" "$GEN"
say() { echo -e "\n########## $(date '+%m/%d %H:%M') r3dg: $* ##########"; }
tok() { cat "$P/$1" 2>/dev/null; }
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export __EGL_VENDOR_LIBRARY_FILENAMES=${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
export PARC_LIBERO=$LP HF_HUB_CACHE=$ROOT/hf HF_HOME=$ROOT/hf
mkdir -p "$ROOT/hf"

# ===== 0) 前提(足りなければ止める。黙って 0 本で進まない)=====
for f in "$KIT/work/collect_dpo.py" "$DG_TC" "$KIT/oft_gpu/soup_from_adapters.py" "$DG_SERVER" \
         "$VENDOR/transformers/models/llama/modeling_llama.py" "$KIT/finals_sub/model_weights/hf_cache"; do
  [ -e "$f" ] || { say "★ $f が無い → 止める"; exit 1; }
done
grep -q 'Moo Jin' "$VENDOR/transformers/models/llama/modeling_llama.py" || { say "★ vendor の transformers が fork でない → 止める"; exit 1; }
# 時間の安全弁(TE_BUDGET_SEC = 45 * 60)はサーバを写すときに外す(外さないと 45 分後から後処理なしの手本になる)
SRV_SRC=$W/policy_server_src.py; sed 's/TE_BUDGET_SEC = 45 \* 60/TE_BUDGET_SEC = 10 ** 9/' "$DG_SERVER" > "$SRV_SRC"
grep -q 'TE_BUDGET_SEC' "$SRV_SRC" && ! grep -q 'TE_BUDGET_SEC = 10 \*\* 9' "$SRV_SRC" && { say "★ $DG_SERVER の安全弁が外れない → 止める"; exit 1; }
_ns=$(ls "$LP/libero/libero/assets/scenes" 2>/dev/null | wc -l)
[ "$_ns" -ge 263 ] || { say "★ assets のシーンが $_ns(263 必要)→ 止める"; exit 1; }
[ -n "$(tok .hf_token)" ] || { say "★ HF トークン(main)が無い($P/.hf_token)→ 止める"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
echo "CPU $(nproc) / RAM 空き $(free -g | awk '/^Mem:/{print $7}')GB / ~/data 空き $(free_gb "$P")GB / $ROOT 空き $(free_gb "$ROOT")GB"

# ===== 1) venv(OFT 用 venv_parc。$HOME 側なので前のセッションのものを使う。無ければ box_setup.sh で作る)=====
venv_ok() {
  [ -f "$VENV/pins_v2" ] && PYTHONPATH="$VENDOR:$LP:$KIT" "$PY" - <<'PY' 2>/dev/null
import torch, mujoco, robosuite, msgpack, fastapi, uvicorn, PIL, transformers, numpy
assert torch.cuda.is_available()
assert transformers.__version__.startswith("4.40"), transformers.__version__
assert numpy.__version__ == "1.26.4", numpy.__version__
PY
}
if ! venv_ok; then
  say "venv_parc を作る(box_setup.sh、15〜20 分)"
  VENV="$VENV" ROOT="$ROOT" HF_PAYLOAD=katsukiono/parc2026-box bash "$KIT/oft_gpu/box_setup.sh" || { say "★ box_setup 失敗 → 止める"; exit 1; }
  touch "$VENV/pins_v2"
  venv_ok || { say "★ venv_parc の検査に通らない → 止める"; exit 1; }
fi
mkdir -p "$HOME/.libero"
[ -s "$HOME/.libero/config.yaml" ] || cat > "$HOME/.libero/config.yaml" <<CFG
assets: $LP/libero/libero/assets
bddl_files: $LP/libero/libero/bddl_files
benchmark_root: $LP/libero/libero
datasets: $LP/datasets
init_states: $LP/libero/libero/init_files
CFG
# 動きぶれ(Sensor Noise の noise_1〜10)は ImageMagick が要る(本体はセル 2 の apt、Python 側の Wand はここ)
"$PY" -c "import wand.image" 2>/dev/null || "$PY" -m pip install -q Wand > "$W/wand_pip.log" 2>&1
"$PY" - <<'PY' && echo "動きぶれ(ImageMagick): 使える" || say "★ 動きぶれが使えない(noise_1〜10 の課題は収集器が落ちる → その課題は 0 本)"
import ctypes, io
import numpy as np
from PIL import Image
from wand.api import library as L
from wand.image import Image as Wi
L.MagickMotionBlurImage.argtypes = (ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double)
b = io.BytesIO(); Image.fromarray(np.full((64, 64, 3), 128, np.uint8)).save(b, format="PNG")
with Wi(blob=b.getvalue()) as w:
    L.MagickMotionBlurImage(w.wand, 20.0, 10.0, 30.0); assert len(w.make_blob()) > 0
PY

# ===== 2) 重み: 公開ベース → R1(f5rep ckpt_27000 を焼く)=====
if [ ! -f "$ROOT/oft_model/config.json" ]; then
  say "公開ベース $BASE_REPO(15GB)"
  "$PY" - "$BASE_REPO" "$ROOT/oft_model" <<'PY' || { say "★ ベースの取得失敗 → 止める"; exit 1; }
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], max_workers=8)
PY
fi
R1=$ROOT/model_r1base; [ "$DG_ADAPTER" = runs/f5rep/ckpt_27000 ] || R1=$ROOT/model_$(echo "$DG_ADAPTER" | tr / _)
if [ ! -f "$R1/.complete" ]; then
  say "重みを焼く(公開ベース + $DG_ADAPTER)→ $R1"
  D=$ROOT/r1_adapter; rm -rf "$D" "$R1"; mkdir -p "$D"
  HF_TOKEN=$(tok .hf_token) "$PY" - "$D" "$DG_ADAPTER" <<'PY' || { say "★ $DG_ADAPTER の取得失敗 → 止める"; exit 1; }
import os, sys
from huggingface_hub import snapshot_download
snapshot_download('katsukiono/parc2026-box', repo_type='dataset', token=os.environ.get('HF_TOKEN') or None,
                  allow_patterns=[sys.argv[2] + '/*'], local_dir=sys.argv[1])
PY
  # HF の runs/ では頭部のファイル名の "--" が "__" に置き換わっている(soup_from_adapters は "--" を探す)
  for _f in "$D/$DG_ADAPTER"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
  PYTHONPATH="$VENDOR" "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/oft_model" --a "$D/$DG_ADAPTER" --b "$D/$DG_ADAPTER" \
    --vendor "$VENDOR" --out "$R1" || { rm -rf "$R1"; say "★ 重みの焼きに失敗 → 止める"; exit 1; }
  rm -rf "$D"; touch "$R1/.complete"
fi
ls "$R1" | head -30
touch "$ST/r3dg_setup"

# ===== 3) 課題の一覧(T1 → T2、Track の中は固定の乱数で並べ替え)=====
if [ -n "$DG_TASKS" ]; then grep -v '^$' "$DG_TASKS" > "$W/tasks_all.txt"; echo "  課題の一覧 $DG_TASKS: $(grep -c . "$W/tasks_all.txt") 課題"
else "$PY" - "$DG_TC" "$W/tasks_all.txt" "$DG_TRACKS" <<'PY' || { say "★ 課題の一覧を作れない"; exit 1; }
import sys, json, random
tc = json.load(open(sys.argv[1])); out = sys.argv[2]; tracks = sys.argv[3].split()
CAT = {"T1": ["Background Textures", "Light Conditions"],
       "T2": ["Robot Initial States", "Sensor Noise", "Camera Viewpoints", "Objects Layout"]}
names = {}
for suite, rows in tc.items():
    for r in rows:
        names.setdefault(r["category"], []).append(r["name"])
pick = []
for t in tracks:
    xs = sorted(n for c in CAT[t] for n in names.get(c, []))
    random.Random(20261029).shuffle(xs); pick += xs
    print(f"  {t}: {len(xs)} 課題({', '.join(f'{c} {len(names.get(c, []))}' for c in CAT[t])})")
open(out, "w").write("\n".join(pick) + "\n"); print(f"  合計 {len(pick)} 課題 → {out}")
PY
fi

# ===== 4) サーバ(平均化 OFT)を N 本 =====
GFREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
RFREE=$(free -g | awk '/^Mem:/{print $7}')
N=${DG_N:-$(( GFREE / 17000 ))}; NR=$(( (RFREE - 16) / 8 )); [ "$N" -gt "$NR" ] && N=$NR; [ "$N" -gt "$DG_NMAX" ] && N=$DG_NMAX; [ "$N" -lt 1 ] && N=1
say "サーバ $N 本(GPU 空き ${GFREE}MiB・RAM 空き ${RFREE}GB、1 本 約 16GB)"
SRVS=()
start_srv() {  # start_srv <k>
  local k=$1 d=$W/srv_$1
  rm -rf "$d"; mkdir -p "$d/model_weights/policy"
  cp "$SRV_SRC" "$d/policy_server.py"; ln -s "$VENDOR" "$d/vendor"
  for f in "$R1"/*; do case $f in *_checkpoint.pt) ln -s "$f" "$d/model_weights/";; */.complete) ;; *) ln -s "$f" "$d/model_weights/policy/";; esac; done
  ln -s "$KIT/finals_sub/model_weights/hf_cache" "$d/model_weights/hf_cache"
  # ★ サーバは同梱の hf_cache を読む(HF_HUB_CACHE を外す)。採点と同じく env なし
  env -u HF_HUB_CACHE -u HF_HOME "$PY" "$d/policy_server.py" --port $((PORT0 + k)) > "$P/dg_srv_$k.log" 2>&1 &
  SRVS[$k]=$!
  for _ in $(seq 1 120); do
    curl -s -o /dev/null "http://127.0.0.1:$((PORT0 + k))/health" && break
    grep -q Traceback "$P/dg_srv_$k.log" && break; sleep 5
  done
  curl -s -o /dev/null "http://127.0.0.1:$((PORT0 + k))/health" || { say "★ サーバ $k が起きない"; tail -20 "$P/dg_srv_$k.log"; return 1; }
  grep -q 'LlamaSdpaAttention' "$P/dg_srv_$k.log" || { say "★ サーバ $k の attention が SDPA でない(fork が効かず 28% に縮退)"; grep -E '起動検証|警告' "$P/dg_srv_$k.log"; return 1; }
  echo "  サーバ $k: port $((PORT0 + k)) pid ${SRVS[$k]}($(grep -cE 'ウォームアップ完了' "$P/dg_srv_$k.log") 回ウォームアップ)"
}
stop_all() { for p in "${CLIS[@]:-}" "${SRVS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; }
trap 'stop_all' EXIT
for k in $(seq 0 $((N - 1))); do start_srv "$k" || { [ "$k" -eq 0 ] && exit 1; N=$k; break; }; done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader

# ===== 5) 収集 =====
push() { command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push >> "$P/dg_push.log" 2>&1; echo "$(date '+%m/%d %H:%M') push rc=$?" >> "$P/dg_push.log" ) 9>"$ROOT/.push.lock"; }
( while sleep $((DG_PUSH_MIN * 60)); do push; done ) & PUSHER=$!
CLIS=()
run_pass() {  # run_pass <k>: init k・seed 42+k を 1 課題 1 本
  local k=$1 out=$GEN/${DG_GEN}_i$1 i n
  mkdir -p "$out"
  rm -f "$W"/shard_*.txt
  awk -v n="$N" -v d="$W/shard_" '{ print > (d (NR-1) % n ".txt") }' "$W/tasks_all.txt"   # 輪番 = 各組の一覧も T1 → T2 の順
  CLIS=()
  for i in $(seq 0 $((N - 1))); do
    n=$(grep -c . "$W/shard_$i.txt")
    env PARC_POLICY_URL="http://127.0.0.1:$((PORT0 + i))" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=$((42 + k)) PARC_INIT_OFF="$k" \
        PARC_TASKS_LENIENT=1 PARC_TASKS_ORDER=file PARC_TC="$DG_TC" PARC_TASKS="$W/shard_$i.txt" PARC_OUT="$out" \
        PARC_MODEL_PATH="$R1" PARC_MODEL_ID="$DG_MODEL_ID" PARC_ROUND=$((30 + k)) PARC_T1_TASKS_CSV="$W/t1csv_$i.csv" \
        PYTHONPATH="$LP:$KIT" "$PY" "$KIT/work/collect_dpo.py" 1 "$n" >> "$P/${LOGP}_i${k}_$i.log" 2>&1 &
    CLIS[$i]=$!
  done
  local t0; t0=$(date +%s)
  while :; do
    local alive=0; for p in "${CLIS[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
    [ "$alive" -eq 0 ] && break
    if [ "$(date +%s)" -ge "$END" ]; then say "時間切れ(パス $k の途中)→ 収集を止める"; for p in "${CLIS[@]}"; do kill "$p" 2>/dev/null; done; sleep 10; return 2; fi
    if [ "$(free_gb "$P")" -lt "$DG_MIN_FREE_GB" ]; then say "★ ~/data の空き $(free_gb "$P")GB → 収集を止める"; for p in "${CLIS[@]}"; do kill "$p" 2>/dev/null; done; sleep 10; return 3; fi
    sleep 60
    if [ $(( ($(date +%s) - t0) % 600 )) -lt 60 ]; then
      local got; got=$(ls "$out" 2>/dev/null | grep -c npz)
      echo "$(date '+%m/%d %H:%M') パス $k: $got 課題・$(( ($(date +%s) - t0) / 60 )) 分・1 本 $(( ($(date +%s) - t0) / (got > 0 ? got : 1) )) 秒(全体)・組 $alive 本が稼働"
      for i in $(seq 0 $((N - 1))); do tail -c 400 "$P/${LOGP}_i${k}_$i.log" | tr '\r' '\n' | grep -E '累計' | tail -1 | cut -c1-120 | sed "s/^/    [$i] /"; done
    fi
  done
  local got; got=$(ls "$out" 2>/dev/null | grep -c npz)
  say "パス $k 完了: $got / $(grep -c . "$W/tasks_all.txt") 課題(解決できない課題は collect_dpo のログに「除外」)"
  touch "$ST/${STP}_i$k"; return 0
}
for k in $DG_PASSES; do
  [ -f "$ST/${STP}_i$k" ] && { say "パス $k は済み"; continue; }
  say "パス $k(init $k・seed $((42 + k))、$(grep -c . "$W/tasks_all.txt") 課題 × 1 本、$N 組)"
  run_pass "$k"; rc=$?
  push
  [ $rc -ne 0 ] && break
done
kill "$PUSHER" 2>/dev/null
stop_all; sleep 5
# 集計(成功・衝突・本数)
"$PY" - "$GEN" "$DG_GEN" <<'PY' || true
import sys, glob, json, numpy as np
for d in sorted(glob.glob(sys.argv[1] + "/" + sys.argv[2] + "_i*")):
    n = s = c = 0
    for f in glob.glob(d + "/*.npz"):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        for e in m.get("episodes", []):
            n += 1; s += bool(e.get("success")) and not e.get("collided"); c += bool(e.get("collided"))
    print(f"  {d.rsplit('/', 1)[1]}: {n} 本・成功(非衝突){s}・衝突 {c}")
PY
push
say "R3DG_DONE"
