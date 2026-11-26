#!/bin/bash
# Runpod の Pod(runpod_collect.sh の r01〜r07 済み: /workspace/parc に kit・LIBERO-plus・finrepo・venv_parc・
# venv_pi・oft_model)で、OpenVLA-OFT の **Track2 バランス配合(bal レグ)を 1 エポック SFT** し、
# 中間 ckpt を残し、各 ckpt を対応評価(t2 40 / t1_ruler 90)して曲線表を出し、終点だけ提出 zip + 公式 tier1。
# 手順書は oft_gpu/RUNPOD.md「学習」。
#
#   HF_PAYLOAD=katsukiono/parc2026-box bash /workspace/parc/kit/oft_gpu/runpod_train.sh 2>&1 | tee -a /workspace/parc/state/train.log
#
# レグ(LEG、既定 bal): LEG=bal は従来どおり(パス・スタンプ・HF 置き場・ポートは変えない)。LEG≠bal は
#   train_$LEG / data_$LEG / runs/${LEG}_s$SEED / results/${LEG}_* / eval_${LEG}<step>_* / HF runs/$LEG/ /
#   zips/sub_$LEG.zip / ポート 8110〜 / スタンプ ${LEG}_u** に分かれ、bal と同じ Pod で共存できる
#   (u01〜u03 のプール類は共有)。step 0(ベース)の評価は bal 側の eval_bal0_* があれば再利用する。
#   Track1 向け例(RUNPOD.md「学習」):
#     LEG=t1bal BAL_CATS="Light Conditions,Background Textures,Language Instructions" BAL_CAP=2500 \
#       BAL_STEPS=<1 epoch の 0.5 倍> BAL_EVAL_STEPS="18000 27000 36000 END" HF_PAYLOAD=... bash runpod_train.sh
#   既存レシピ「t2 レグ」を bal と同じ物差しで測る例(LEG=t2mix。LEG 名は末尾英字が要るので t2 そのものは不可。t2* は MIX_LEG=t2 が既定:
#   dpo_data + pool_pi05 の RIS、GROUPS.json 無し、トレーナーは PARC_CHUNK_STRIDE=10 の従来経路。1 エポック換算が無いので BAL_STEPS 必須。ポート 8130〜):
#     LEG=t2mix BAL_STEPS=27000 BAL_EVAL_STEPS="18000 27000" HF_PAYLOAD=... bash runpod_train.sh
#
# ステージ(スタンプ AND 成果物の実在で再開可能。同じコマンドをもう一度で続きから):
#   u01 前提(GPU / ディスク / HF 認証 / kit の要件 / venv / ベース重み)         1 分
#   u02 データ搬入確認(pool_pi05 は HF から fetch、他は Mac から rsync 済みを確認)  5 分
#   u03 pool_lp(Sylvest/libero_plus_lerobot 全量 14,347 本 → npz)+ pool_lp_lang   60〜90 分(DL 15GB + 変換)
#   u10 make_mix bal(配合表 → results/bal_mix.md)+ 1 エポックの STEPS 換算          2 分
#   u15 20 step ベンチ(batch 1 × accum 16 固定。秒/step だけ測る)                   10〜20 分(全 JPEG 読込込み)
#   u20 学習(STEPS micro-step、--save-every 9000。ckpt は runs/ に全部残す)           STEPS × 秒/step
#   u40 終点アダプタの焼き込み(soup 無し・単体)→ 提出 zip                          15 分
#   u50 公式 tier1(track1 / track2、終点 zip のみ)                                   30〜60 分
#   u60 各 ckpt の対応評価(t2 40 × EVAL_EPS / t1_ruler 90 × EVAL_EPS)               ckpt あたり 2〜3 時間 ÷ 並列数
#   u70 曲線表(results/bal_curve.md + 全レグ横並び results/ab_curve.md)
#   u90 HF へ退避(アダプタ・結果・配合表。zip は最後に 1 回)
#   u99 「Pod を stop/terminate せよ」
#
# 設計(ユーザー決定 2026-09-05): **変数はデータ配合だけ**。lr 1e-4 / batch 1 × accum 16 / LoRA r32 / seed 0 は
#   勝者レシピ(box_chain の s20、f5b → ckpt_18000)と同一。STEPS は 1 エポック(bal_epoch.py)から自動計算。
#   ★ 1 エポック = 重み付き 10,500 本 × 平均 16 境界サンプル/本 ≈ 170k micro-step(Mac で事前計算。
#     設計時の概算 6〜7 万の 2.5 倍)。BAL_EPOCHS(既定 1)か BAL_STEPS で上書きできる。
set -uo pipefail

# ===== 設定 =====
export HF_PAYLOAD=${HF_PAYLOAD:-katsukiono/parc2026-box}
export ROOT=${ROOT:-/workspace/parc}
KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; FIN=$ROOT/finrepo
VENV=${VENV:-/workspace/venv_parc}; PY=$VENV/bin/python            # LIBERO + OFT(fork transformers は vendor)
VPI=${VPI:-/workspace/venv_pi}; PYPI=$VPI/bin/python               # lp_to_npz(av/pyarrow)+ HF up/download
VBOOT=/workspace/venv_boot; PYBOOT=$VBOOT/bin/python
P=$ROOT/state; ST=$P/stamps; RES=$P/results; POOLS=$ROOT/pools; STG=$ROOT/stage
# --- レグ(LEG)。bal は従来と完全同一。他は名前空間を分ける(SP=スタンプ/ログ接頭辞、bal では空) ---
LEG=${LEG:-bal}
[[ "$LEG" =~ ^[a-z][a-z0-9_]*[a-z]$ ]] || { echo "★ LEG='$LEG' は [a-z][a-z0-9_]*[a-z] の形(末尾は英字。bal_curve.py が eval_<leg><step>_* を分解するため。t2 レシピは LEG=t2mix)"; exit 1; }
if [ "$LEG" = bal ]; then SP=""; else SP="${LEG}_"; fi
# 評価ポートの既定表(レグ別。同じ Pod で共存するレグ同士が重ならないように): bal 8100〜 / t2mix(t2*) 8130〜 / 他(t1bal 等) 8110〜
case $LEG in bal) EVAL_PORT0=${EVAL_PORT0:-8100};; t2*) EVAL_PORT0=${EVAL_PORT0:-8130};; *) EVAL_PORT0=${EVAL_PORT0:-8110};; esac
# --- 配合(MIX_LEG)。bal 系 = make_mix --leg bal(GROUPS.json / SELECT.json、カテゴリ均等)。
#     t2 = 既存レシピ「t2 レグ」(make_mix --leg t2: dpo_data 全部 + pool_pi05 の Robot Initial States、
#     GROUPS.json 無し → トレーナーは PARC_CHUNK_STRIDE=10 の従来経路。box_chain の s10/s20 と同じ)。
#     LEG=t2mix(LEG 名は末尾英字が必要なので t2 そのものは使えない。t2* なら)既定 MIX_LEG=t2。bal / t1bal の既定は bal(挙動不変)。
case $LEG in t2*) MIX_LEG=${MIX_LEG:-t2};; *) MIX_LEG=${MIX_LEG:-bal};; esac
case $MIX_LEG in bal|t1|t2|f5) ;; *) echo "★ MIX_LEG='$MIX_LEG' は bal / t1 / t2 / f5 のどれか"; exit 1;; esac
TR=$ROOT/train_$LEG                # data_$LEG / task_meta / bench
DATA=$TR/data_$LEG; META=$TR/task_meta_$LEG.json
RUNS=$ROOT/runs                    # ★ 中間 ckpt はここに全部残す(削除の規律: 中間 ckpt は消さない)
ZIPS=$ROOT/zips
export HF_HOME=${HF_HOME:-/workspace/hf}; export HF_HUB_CACHE=$HF_HOME
export MPLBACKEND=Agg
export PARC_OFT_MODEL=$ROOT/oft_model
VENDOR=$KIT/finals_sub/vendor
RATE=${RATE:-2.09}                 # $/h(RTX PRO 6000 Blackwell)
# --- 勝者レシピ(box_chain s20 の f5b と同じ。★変えない) ---
BATCH=${BATCH:-1}; ACCUM=${ACCUM:-16}; LR=1e-4; SEED=0; STRIDE=10   # ★ 箱の勝者 f5b は batch 4 × accum 16(実効 64)。bal/t1bal は batch 1 で回した(実効 16)   # STRIDE: GROUPS.json があるとトレーナーは無視(表示用)。無い mix(t2)では PARC_CHUNK_STRIDE=10 として効く(π 産一様)
# --- bal のノブ ---
BAL_CAP=${BAL_CAP:-1500}
BAL_CATS=${BAL_CATS:-}                          # make_mix --cats(空=7 カテゴリ全部)。t1bal は T1 の 3 カテゴリ
BAL_EPOCHS=${BAL_EPOCHS:-1}                     # 1 エポックの何倍回すか(小数可)
BAL_STEPS=${BAL_STEPS:-}                        # 指定すると STEPS を直接上書き。★ GROUPS.json の無い mix(MIX_LEG≠bal)では必須(1 エポック換算が無い)
[ "$MIX_LEG" = bal ] || [ -n "$BAL_STEPS" ] || { echo "★ MIX_LEG=$MIX_LEG は 1 エポック換算(bal_epoch.py)が無い。BAL_STEPS=<micro-step 数> を指定する(例 27000)"; exit 1; }
BAL_SAVE_EVERY=${BAL_SAVE_EVERY:-9000}
BAL_EVAL_STEPS=${BAL_EVAL_STEPS:-"0 9000 18000 27000 36000 45000 END"}   # 0=ベース(素) END=終点
BAL_EVAL_PAR=${BAL_EVAL_PAR:-2}                 # 評価レーン数(ckpt ごとにポート EVAL_PORT0+i: bal 8100〜 / 他 8110〜。VRAM 15GB/レーン、ディスク 15GB/レーン)
EVAL_EPS=${EVAL_EPS:-4}; EVAL_SEED0=${EVAL_SEED0:-200}    # box_chain の t12_eval と同じ
TIER1_EPS=${TIER1_EPS:-5}
BAL_UP_ZIP=${BAL_UP_ZIP:-1}                     # 終点 zip(15GB)を HF に上げる(最後に 1 回)
BAL_MIN_FREE_GB=${BAL_MIN_FREE_GB:-60}          # u01 で要求する /workspace の空き
LP_WORKERS=${LP_WORKERS:-12}
OFT_REPO=${OFT_REPO:-Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata}
LP_REPO=${LP_REPO:-Sylvest/libero_plus_lerobot}
mkdir -p "$P" "$ST" "$RES" "$POOLS" "$STG" "$TR" "$RUNS" "$ZIPS" "$P/logs" "$P/t1csv"
CHAIN_T0=$(date +%s)

say() { local el; el=$(( $(date +%s) - CHAIN_T0 ))
        echo -e "\n########## $(date '+%m/%d %H:%M') $* ##########"
        printf "  経過 %d 分 ≈ \$%.2f (@\$%s/h)\n" $((el / 60)) "$(echo "$el * $RATE / 3600" | bc -l)" "$RATE"
        df -h /workspace 2>/dev/null | tail -1 | awk '{print "  disk /workspace: avail", $4}'
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | awk '{print "  gpu:", $0}'; }
eta() { echo "  見込み: $*"; }
stamp() { touch "$ST/$1"; }
need() { [ -f "$ST/$1" ] && [ -e "$2" ] && return 1 || return 0; }   # 0=やる
free_gb() { df -Pm "${1:-/workspace}" 2>/dev/null | tail -1 | awk '{print int($4/1024)}'; }
guard_disk() { local f; f=$(free_gb); [ "${f:-0}" -ge "${1:-20}" ] || { echo "★ /workspace の空き ${f}GB < ${1:-20}GB。中断"; exit 1; }; }
envsim() { export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
                  PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"; }
wait_http() {  # wait_http <url> <logfile> [秒]
  local i; for i in $(seq 1 "$(( ${3:-300} / 5 ))"); do
    curl -s -o /dev/null "$1" && return 0
    grep -q "Traceback" "$2" 2>/dev/null && { echo "★ サーバ起動失敗"; tail -15 "$2"; return 1; }
    sleep 5; done; echo "★ サーバ待ちタイムアウト"; tail -15 "$2"; return 1; }
fetch() {  # fetch <repo内パス> <展開先> ; tar は展開後に削除
  local rel=$1 dst=$2 f
  f=$("$PYBOOT" - "$rel" <<EOF
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("$HF_PAYLOAD", sys.argv[1], repo_type="dataset", local_dir="$ROOT/payload"))
EOF
) || return 1
  mkdir -p "$dst"; tar --zstd --no-same-owner -xf "$f" -C "$dst" 2>> "$P/untar_err.log" || return 1; rm -f "$f"; }
hf_up() {  # hf_up <local file> <repo 内パス>  (2GB 超なら呼ぶ側で split する)
  "$PYPI" - "$1" "$2" <<'EOF'
import os, sys
from huggingface_hub import HfApi
f, dst = sys.argv[1], sys.argv[2]
print(f"   upload {dst} {os.path.getsize(f)/1e9:.2f}GB", flush=True)
HfApi().upload_file(path_or_fileobj=f, path_in_repo=dst, repo_id=os.environ["HF_PAYLOAD"], repo_type="dataset")
EOF
}
hf_up_dir_tar() {  # hf_up_dir_tar <dir> <repo 内パス(拡張子なし)> : tar.zst を 2GB 分割して上げ、一覧で実在確認
  local d=$1 rel=$2 name; name=$(basename "$rel")
  rm -f "$STG/$name".tar.zst.part_* "$STG/$name.sha256"
  tar --zstd -cf - -C "$(dirname "$d")" "$(basename "$d")" | split -b 2000m -d - "$STG/$name.tar.zst.part_" || return 1
  (cd "$STG" && sha256sum "$name".tar.zst.part_* > "$name.sha256")
  "$PYPI" - "$STG" "$name" "$(dirname "$rel")" <<'EOF' || return 1
import sys, os, glob
from huggingface_hub import HfApi
stg, name, sub = sys.argv[1], sys.argv[2], sys.argv[3]
repo = os.environ["HF_PAYLOAD"]; api = HfApi()
files = sorted(glob.glob(os.path.join(stg, name + ".tar.zst.part_*"))) + [os.path.join(stg, name + ".sha256")]
for f in files:
    dst = sub + "/" + os.path.basename(f)
    print("   upload", dst, f"{os.path.getsize(f)/1e9:.2f}GB", flush=True)
    api.upload_file(path_or_fileobj=f, path_in_repo=dst, repo_id=repo, repo_type="dataset")
have = set(api.list_repo_files(repo, repo_type="dataset"))
miss = [os.path.basename(f) for f in files if sub + "/" + os.path.basename(f) not in have]
if miss:
    raise SystemExit("★ アップロード後に見えない: " + ", ".join(miss))
print("   OK:", len(files), "files")
EOF
  rm -f "$STG/$name".tar.zst.part_*
}

# ★ コンテナ層(apt で入れた libEGL.so.1 等)は Pod の stop/start で消える(9/6 実測)。毎回入れ直す
[ -e /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > /dev/null 2>&1
# ★ Sensor Noise の motion_blur 変種は ImageMagick(wand) 必須。無いと評価/収集器がそのタスクで落ちる(9/6 実測)
/workspace/venv_parc/bin/python -c "import wand.image" 2>/dev/null || { apt-get install -y -qq libmagickwand-dev > /dev/null 2>&1; /workspace/venv_parc/bin/pip install -q Wand; }
# ===== u01: 前提 =====
for t in zstd curl bc unzip; do
  command -v $t >/dev/null || { echo "  $t を入れる"; { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $t; } >/dev/null 2>&1; }
done
say "u01 前提確認"; eta "1 分"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || { echo "★ nvidia-smi が無い。GPU Pod ではない"; exit 1; }
[ -x "$PYBOOT" ] || { echo "★ $VBOOT が無い(runpod_collect.sh の r01 が済んでいない)"; exit 1; }
[ -x "$PY" ] && [ -f "$VENV/rp_ok" ] || { echo "★ venv_parc が無い/未完(runpod_collect.sh の r04)"; exit 1; }
[ -x "$PYPI" ] && [ -f "$VPI/pi_ok" ] || echo "(venv_pi 無し。OFT の学習/評価には不要なので続行。π が要る段で作り直す)"
[ -f "$ROOT/oft_model/config.json" ] && ls "$ROOT/oft_model"/*_checkpoint.pt >/dev/null 2>&1 \
  || { echo "★ oft_model が無い(runpod_collect.sh の r06)"; exit 1; }
[ -e "$LP/libero/libero/__init__.py" ] || { echo "★ LIBERO-plus が無い(r03)"; exit 1; }
[ -d "$LP/libero/libero/assets/textures" ] || { echo "★ LIBERO アセットが無い(r03)"; exit 1; }
[ -f "$FIN/evaluate.sh" ] || echo "(finrepo が無い → u50 の公式 tier1 はスキップ。HF の code/finrepo.tar.zst を fetch すれば動く)"
[ -f "$ST/u01_disk" ] || { guard_disk "$BAL_MIN_FREE_GB"; stamp u01_disk; }
if ! "$PYBOOT" - <<'EOF'
from huggingface_hub import HfApi
try:
    HfApi().whoami(); print("  HF 認証 OK")
except Exception as e:
    raise SystemExit(f"NG: {type(e).__name__}")
EOF
then
  cat <<'MSG'
★ HF トークンが読めない(pool_pi05 の取得と退避に要る)。次のどちらかをしてから再実行:
   a) SSH で:  export HF_TOKEN=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^HF_TOKEN=//p')
   b) huggingface-cli login
MSG
  exit 1
fi
# kit の要件(bal 対応版か)。古い kit なら Mac で `bash oft_gpu/pack_payload.sh kit` を上げ直す
for f in oft/train_oft_sft.py oft/convert_data.py oft_gpu/make_mix.py oft_gpu/bal_epoch.py oft_gpu/bal_curve.py \
         oft_gpu/soup_from_adapters.py oft_gpu/make_sub_zip.sh oft_gpu/oft_server_ab.py oft/oft_server.py \
         work/collect_dpo.py work/dpo_data_loader.py work/lp_to_npz.py work/make_lang_pool.py \
         work/evalcfg/tc.json work/evalcfg/t2_tasks.txt work/evalcfg/t1_ruler_tasks.txt \
         finals_sub/policy_server.py finals_sub/vendor finals_sub/model_weights/hf_cache finals_sub/requirements.txt; do
  [ -e "$KIT/$f" ] || { echo "★ kit に $f が無い(古い kit。Mac で pack_payload.sh kit を上げ直す)"; exit 1; }
done
grep -q "GROUPS.json" "$KIT/oft/train_oft_sft.py" || { echo "★ kit の train_oft_sft.py が GROUPS.json 未対応(古い kit)"; exit 1; }
grep -q "SELECT.json" "$KIT/oft/convert_data.py" || { echo "★ kit の convert_data.py が SELECT.json 未対応(古い kit)"; exit 1; }
grep -q "pool_rp_oft_objects" "$KIT/oft_gpu/make_mix.py" || { echo "★ kit の make_mix.py が pool_rp 未登録(古い kit)"; exit 1; }
grep -q "PARC_T1_TASKS_CSV" "$KIT/work/collect_dpo.py" || { echo "★ kit の collect_dpo.py が並列非対応(古い kit)"; exit 1; }
if [ "$LEG" != bal ] || [ -n "$BAL_CATS" ]; then
  grep -q -- "--cats" "$KIT/oft_gpu/make_mix.py" || { echo "★ kit の make_mix.py が --cats 未対応(古い kit)"; exit 1; }
  grep -q -- "--ab" "$KIT/oft_gpu/bal_curve.py" || { echo "★ kit の bal_curve.py が --ab(全レグ横並び)未対応(古い kit)"; exit 1; }
fi
PYTHONPATH="$KIT/finals_sub/vendor" "$PY" -c "import peft, transformers; print('  peft', peft.__version__, '| transformers', transformers.__version__)" \
  || { echo "★ venv_parc に peft が無い(box_setup.sh の途中で止まっている)"; exit 1; }
# fork でない transformers に解決すると学習も評価も無音で縮退する(28%)。vendor を先頭にした時に fork が見えるか
PYTHONPATH="$VENDOR" "$PY" - <<'EOF' || exit 1
import transformers, pathlib
p = pathlib.Path(transformers.__file__).parent / "models/llama/modeling_llama.py"
n = p.read_text().count("Moo Jin")
print(f"  transformers → {transformers.__file__} (Moo Jin {n} 箇所)")
assert n > 0, "★ vendor の transformers が fork でない"
EOF
# 公式ハーネスの T3 init/bddl symlink(box_chain s01 と同じ。tier1 を --track で絞っても register は全 track を読む)
if [ -f "$FIN/evaluate.sh" ]; then
  for _sub in init_files bddl_files; do
    T3D="$LP/libero/libero/$_sub/libero_t3"
    [ -L "$T3D" ] && rm -f "$T3D"
    mkdir -p "$T3D"
    ln -sf "$FIN/compe/t3/assets/$_sub/libero_t3/"* "$T3D/" 2>/dev/null || true
  done
fi
# $HOME は揮発: LIBERO 設定と EGL vendor を毎回書く(runpod_collect r04 と同じ)
mkdir -p /usr/share/glvnd/egl_vendor.d "$HOME/.libero"
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || \
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cat > "$HOME/.libero/config.yaml" <<CFGEOF
assets: $LP/libero/libero/assets
bddl_files: $LP/libero/libero/bddl_files
benchmark_root: $LP/libero/libero
datasets: $LP/datasets
init_states: $LP/libero/libero/init_files
CFGEOF
# 収集チェーンのサーバが残っていれば止める(VRAM 15GB×N を空ける。学習と評価はこのチェーンが自分で立てる)
# ★ KEEP_COLLECT_SERVERS=1 なら殺さない(学習と並走で復帰データ収集を回す。π 7GB×3 + 学習 54GB + 評価 17GB < 96GB)
if [ "${KEEP_COLLECT_SERVERS:-0}" != 1 ]; then
for f in "$P"/srv_oft_*.pid "$P"/srv_pi_*.pid; do
  [ -s "$f" ] && { echo "  収集サーバ $(basename "$f") を停止"; kill "$(cat "$f")" 2>/dev/null; rm -f "$f"; }
done
pkill -f "srv_oft_[0-9]*/policy_server.py" 2>/dev/null; pkill -f "srv_pi_[0-9]*/policy_server.py" 2>/dev/null; true
fi

# ===== u02: データ搬入確認 =====
# bal の CAT_SOURCES(make_mix.py)が使うのは pool_pi05 / pool_oft / pool_t2boost / pool_lp / pool_lp_lang / pool_rp_*。
# dpo_data は bal では使わない(fetch しない)。MIX_LEG≠bal(t2 等)は逆に dpo_data + pool_pi05 だけ(下で fetch)。
say "u02 データ搬入確認 ($POOLS)"; eta "pool_pi05 の fetch に 5 分(6.6GB)"
if need u02_pi05 "$POOLS/pool_pi05"; then
  guard_disk 30
  echo "  pool_pi05 を HF から取得 (data/pool_pi05.tar.zst)"
  fetch data/pool_pi05.tar.zst "$POOLS" || { echo "★ pool_pi05 の取得失敗"; exit 1; }
  [ -d "$POOLS/pool_pi05" ] || { echo "★ 展開後に $POOLS/pool_pi05 が無い(tar の中身を確認)"; exit 1; }
  stamp u02_pi05
fi
# MIX_LEG≠bal(t2 等)は dpo_data + pool_pi05 だけで配合する(box_chain s01/s10 と同じ入力)。dpo_data は HF data/dpo_data.tar.zst
if [ "$MIX_LEG" != bal ]; then
  if need u02_dpo "$POOLS/dpo_data"; then
    guard_disk 20
    echo "  dpo_data を HF から取得 (data/dpo_data.tar.zst)"
    fetch data/dpo_data.tar.zst "$POOLS" || { echo "★ dpo_data の取得失敗"; exit 1; }
    [ -d "$POOLS/dpo_data" ] || { echo "★ 展開後に $POOLS/dpo_data が無い(tar の中身を確認)"; exit 1; }
    stamp u02_dpo
  fi
  n_dpo=$(ls "$POOLS/dpo_data"/*.npz 2>/dev/null | wc -l); n_pi=$(ls "$POOLS/pool_pi05"/*.npz 2>/dev/null | wc -l)
  echo "  dpo_data: $n_dpo npz / pool_pi05: $n_pi npz(MIX_LEG=$MIX_LEG の入力)"
  [ "$n_dpo" -ge 100 ] && [ "$n_pi" -ge 2000 ] || { echo "★ dpo_data(≥100) / pool_pi05(≥2000) が足りない"; exit 1; }
fi
MISSING=0
chk_pool() {  # chk_pool <name> <最低 npz 数>
  local n; n=$(ls "$POOLS/$1"/*.npz 2>/dev/null | wc -l)
  if [ "$n" -ge "$2" ]; then echo "  $1: $n npz / $(du -sh "$POOLS/$1" | cut -f1)"
  else echo "  ★ $1: $n npz(< $2) → Mac から rsync が要る"; MISSING=1; fi
}
chk_pool pool_pi05 2000
if [ "$MIX_LEG" = bal ]; then
chk_pool pool_oft 700
chk_pool pool_t2boost 150
for k in oft_objects oft_camera oft_noise pi_objects pi_noise; do chk_pool "pool_rp_$k" 50; done
[ -s "$POOLS/lp_episode_labels.csv" ] && echo "  lp_episode_labels.csv: $(wc -l < "$POOLS/lp_episode_labels.csv") 行" \
  || { echo "  ★ lp_episode_labels.csv が無い(u03 の pool_lp 変換に必須)"; MISSING=1; }
[ -s "$POOLS/lp_jerk_cache.json" ] && echo "  lp_jerk_cache.json: あり(任意。無ければ u10 で計算する)" \
  || echo "  lp_jerk_cache.json: 無し(任意。u10 で lp の jerk を計算する。数分)"
else
  echo "  (MIX_LEG=$MIX_LEG → bal 用プール(pool_oft/pool_t2boost/pool_rp_*/pool_lp)は使わない。確認と u03 を飛ばす)"
fi
if [ "$MISSING" = 1 ]; then
  cat <<MSG
★ 足りないものがある。Mac から(SSH の port は runpodctl ssh info で):
   cd ~/dev/PARC2026_pre/work
   rsync -avP -e "ssh -p <port> -i <鍵>" pool_oft pool_t2boost pool_rp/pool_rp_oft_objects pool_rp/pool_rp_oft_camera \\
       pool_rp/pool_rp_oft_noise pool_rp/pool_rp_pi_objects pool_rp/pool_rp_pi_noise \\
       lp_episode_labels.csv lp_jerk_cache.json root@<ip>:$POOLS/
   (pool_rp_* が Pod 側に既にあるならそれで良い。名前が make_mix.py の SOURCE_GROUP と一致していること)
MSG
  exit 1
fi

# ===== u03: pool_lp(全量)+ pool_lp_lang を Pod で生成 =====
# lp_to_npz.py は入力を <kit>/work/libero_plus_lerobot に決め打ちしている → /workspace 側へ symlink。
# Mac は --max-per-group 50 で 186 npz / 8,810 本だったが、Pod はディスクがあるので上限無し(14,347 本、約 14GB)。
LPSRC=$ROOT/lp_src
if [ "$MIX_LEG" = bal ] && need u03_lp "$POOLS/pool_lp/LP_DONE"; then
  say "u03 pool_lp 生成 ($LP_REPO → npz、workers $LP_WORKERS)"; eta "DL 15GB 10 分 + 変換 30〜60 分"
  guard_disk 45
  "$PYPI" -c "import av, pyarrow, PIL" 2>/dev/null || { echo "  av/pyarrow を venv_pi に入れる"; "$VPI/bin/pip" install -q av pyarrow || exit 1; }
  if [ ! -f "$LPSRC/meta/info.json" ] || [ ! -d "$LPSRC/videos" ]; then
    "$PYPI" - <<EOF || { echo "★ $LP_REPO の取得失敗"; exit 1; }
from huggingface_hub import snapshot_download
snapshot_download("$LP_REPO", repo_type="dataset", local_dir="$LPSRC")
EOF
  fi
  echo "  lp_src: $(du -sh "$LPSRC" | cut -f1)"
  [ -e "$KIT/work/libero_plus_lerobot" ] || ln -s "$LPSRC" "$KIT/work/libero_plus_lerobot"
  mkdir -p "$POOLS/pool_lp"
  "$PYPI" "$KIT/work/lp_to_npz.py" --out "$POOLS/pool_lp" --labels "$POOLS/lp_labels.csv" \
    --ep-labels "$POOLS/lp_episode_labels.csv" --workers "$LP_WORKERS" \
    --min-free-gb 15 --max-out-gb 40 2>&1 | tee "$P/logs/lp_to_npz.log" | grep -E "グループ|完了|★" | tail -5
  # 完了判定: ep-labels の (stem, category) グループ数 == pool_lp の npz 数(再実行は既存をスキップするので冪等)
  "$PYPI" - "$POOLS/lp_episode_labels.csv" "$POOLS/pool_lp" <<'EOF' && touch "$POOLS/pool_lp/LP_DONE" && stamp u03_lp
import csv, sys, glob, os
rows = list(csv.DictReader(open(sys.argv[1])))
groups = {(r["stem"], r["category"]) for r in rows}
n = len(glob.glob(os.path.join(sys.argv[2], "*.npz")))
print(f"  pool_lp: {n} npz / 期待 {len(groups)} グループ / エピソード {len(rows)}")
if n < len(groups):
    raise SystemExit(f"★ 未変換 {len(groups)-n} グループ(ディスク停止なら空きを作って再実行。lp_to_npz は既存を飛ばす)")
EOF
  [ -f "$POOLS/pool_lp/LP_DONE" ] || exit 1
fi
if [ "$MIX_LEG" = bal ] && need u03_lang "$POOLS/pool_lp_lang/LANG_DONE"; then
  say "u03 pool_lp_lang 生成 (clean × 言い換え bddl)"; eta "5 分"
  PARC_LIBERO_PLUS="$LP" "$PY" "$KIT/work/make_lang_pool.py" --src "$POOLS/pool_lp" --out "$POOLS/pool_lp_lang" \
    --labels "$POOLS/lp_lang_labels.csv" --per-task 40 --workers 8 2>&1 | tee "$P/logs/make_lang_pool.log" | tail -3
  n=$(ls "$POOLS/pool_lp_lang"/*.npz 2>/dev/null | wc -l)
  [ "$n" -ge 1000 ] && { touch "$POOLS/pool_lp_lang/LANG_DONE"; stamp u03_lang; } \
    || { echo "★ pool_lp_lang が $n 本(< 1000)。ログ: $P/logs/make_lang_pool.log"; exit 1; }
fi
[ "$MIX_LEG" = bal ] && echo "  pool_lp: $(ls "$POOLS/pool_lp"/*.npz | wc -l) npz / pool_lp_lang: $(ls "$POOLS/pool_lp_lang"/*.npz | wc -l) npz"

# ===== u10: make_mix(bal: カテゴリ均等 / t2 等: dpo_data + pool_pi05 の既存レシピ)+ 1 エポック換算 =====
if [ "$MIX_LEG" = bal ]; then
  if need "${SP}u10_mix" "$DATA/GROUPS.json"; then
    say "u10 mix[bal→$LEG] カテゴリ均等 cap=$BAL_CAP cats=${BAL_CATS:-全 7}(pool_rp 込み)"; eta "2 分"
    rm -rf "$DATA"
    SRCS="$POOLS/pool_pi05,$POOLS/pool_oft,$POOLS/pool_t2boost,$POOLS/pool_lp"
    for k in oft_objects oft_camera oft_noise pi_objects pi_noise; do SRCS="$SRCS,$POOLS/pool_rp_$k"; done
    # ★ BAL_SOURCES="pool_pi05"(プール名のカンマ区切り)で教師を絞る / BAL_MIX_EXTRA="--jerk-drop 0 --max-dup 1" を素通し(RIS 単独レグ等)
    [ -n "${BAL_SOURCES:-}" ] && SRCS=$(echo "$BAL_SOURCES" | sed "s#\([^,][^,]*\)#$POOLS/\1#g")
    "$PY" "$KIT/oft_gpu/make_mix.py" --leg bal --cap "$BAL_CAP" ${BAL_CATS:+--cats "$BAL_CATS"} --sources "$SRCS" ${BAL_MIX_EXTRA:-} \
      --lang-pool "$POOLS/pool_lp_lang" --jerk-cache "$POOLS/lp_jerk_cache.json" \
      --tc "$KIT/work/evalcfg/tc.json" --out "$DATA" --meta-out "$META" \
      2>&1 | tee "$P/logs/mix_$LEG.txt" | tail -8
    [ -f "$DATA/GROUPS.json" ] || { echo "★ make_mix 失敗"; exit 1; }
    cp "$DATA/MIX.md" "$RES/${LEG}_mix.md"; stamp "${SP}u10_mix"
  fi
else
  # 既存レシピ(box_chain s10 と同じ引数)。GROUPS.json / SELECT.json / MIX.md は出ない(symlink の平置き + task_meta)。
  #   配合表の代わりに make_mix の stdout(ファイル数・カテゴリ内訳)を results/${LEG}_mix.md に残す
  if need "${SP}u10_mix" "$META"; then
    say "u10 mix[${MIX_LEG}→${LEG}] dpo_data 全部 + pool_pi05 の $([ "$MIX_LEG" = t2 ] && echo 'Robot Initial States' || echo "$MIX_LEG 既定カテゴリ")(GROUPS.json 無し、stride $STRIDE 一様)"; eta "1 分"
    rm -rf "$DATA" "$META"
    # ★ MIX_EXTRA="pool_rp_pi_objects,pool_t2boost:Sensor Noise,..."(pools/ からの相対、f5x レグ)を --extra に素通し
    _EX=""; for _e in $(echo "${MIX_EXTRA:-}" | tr "," " "); do :; done
    if [ -n "${MIX_EXTRA:-}" ]; then _EX=$(echo "$MIX_EXTRA" | sed "s#\([^,][^,]*\)#$POOLS/\1#g"); fi
    "$PY" "$KIT/oft_gpu/make_mix.py" --leg "$MIX_LEG" --dpo "$POOLS/dpo_data" --pi05 "$POOLS/pool_pi05" ${_EX:+--extra "$_EX"} \
      --tc "$KIT/work/evalcfg/tc.json" --out "$DATA" --meta-out "$META" \
      2>&1 | tee "$P/logs/mix_$LEG.txt" | tail -10
    [ -s "$META" ] && [ "$(ls "$DATA"/*.npz 2>/dev/null | wc -l)" -gt 0 ] || { echo "★ make_mix 失敗"; exit 1; }
    { echo "# mix[$MIX_LEG] → $LEG ($(date '+%Y-%m-%d %H:%M'))"; echo
      echo "make_mix.py --leg $MIX_LEG --dpo pools/dpo_data --pi05 pools/pool_pi05(GROUPS.json 無し。PARC_CHUNK_STRIDE=$STRIDE 一様)"; echo
      echo '```'; cat "$P/logs/mix_$LEG.txt"; echo '```'; } > "$RES/${LEG}_mix.md"
    stamp "${SP}u10_mix"
  fi
fi
if [ -f "$DATA/GROUPS.json" ]; then HAS_GROUPS=1; else HAS_GROUPS=0; fi
if [ "$HAS_GROUPS" = 1 ]; then
  if need "${SP}u10_epoch" "$RES/${LEG}_epoch.json"; then
    "$PY" "$KIT/oft_gpu/bal_epoch.py" --data "$DATA" --batch "$BATCH" --accum "$ACCUM" --json "$RES/${LEG}_epoch.json" || exit 1
    stamp "${SP}u10_epoch"
  fi
  EPOCH_STEPS=$("$PY" -c "import json; print(json.load(open('$RES/${LEG}_epoch.json'))['steps'])")
else
  # GROUPS.json の無い mix(t2 等)は bal_epoch.py の対象外 → 1 エポック換算なし。STEPS は BAL_STEPS で与える(u15 のベンチが実サンプル数を出す)
  echo "  GROUPS.json 無し → 1 エポック換算なし(bal_epoch.py は飛ばす。BAL_STEPS 必須)"
  [ -n "$BAL_STEPS" ] || { echo "★ BAL_STEPS が未指定。GROUPS.json の無い mix では STEPS を BAL_STEPS で与える"; exit 1; }
  EPOCH_STEPS="n/a"
fi
if [ -n "$BAL_STEPS" ]; then STEPS=$BAL_STEPS
else STEPS=$(echo "$EPOCH_STEPS * $BAL_EPOCHS / 1" | bc); fi
STEPS=$(( (STEPS + ACCUM - 1) / ACCUM * ACCUM ))     # 最後の micro-batch で更新が走るよう accum の倍数に切上げ
echo "  1 エポック = $EPOCH_STEPS micro-step → STEPS=$STEPS (BAL_EPOCHS=$BAL_EPOCHS${BAL_STEPS:+, BAL_STEPS 上書き}) / 更新 $((STEPS / ACCUM)) 回 / 中間 ckpt 毎 $BAL_SAVE_EVERY"
echo "STEPS=$STEPS" > "$TR/STEPS.txt"

# ===== u15: 20 step ベンチ(batch/accum は固定。秒/step だけ測る) =====
BENCH_OUT=$ROOT/${SP}runs_bench
if need "${SP}u15" "$TR/bench.txt"; then
  say "u15 学習ベンチ (batch=$BATCH accum=$ACCUM 固定)"; eta "10〜20 分(モデル読込 + 全 JPEG 読込込み)"
  if PARC_CHUNK_STRIDE=$STRIDE PYTHONPATH="$KIT/oft" "$PY" "$KIT/oft/train_oft_sft.py" \
      --model "$ROOT/oft_model" --vendor "$VENDOR" --data "$DATA" --loader "$KIT/work" \
      --meta "$META" --out "$BENCH_OUT" --steps 20 --bench 20 \
      --batch "$BATCH" --accum "$ACCUM" --lr "$LR" --seed "$SEED" 2>&1 | tee "$P/logs/bench_$LEG.log" | grep -E "フレーム|学習サンプル|秒/step|★" | tail -8; then
    SPS=$(grep -oE "ベンチ完了 [0-9.]+秒/step" "$P/logs/bench_$LEG.log" | grep -oE "[0-9.]+秒" | tr -d '秒' | tail -1)
    NS=$(grep -oE "学習サンプル [0-9]+" "$P/logs/bench_$LEG.log" | grep -oE "[0-9]+" | tail -1)
    [ -n "$SPS" ] || { echo "★ 秒/step が取れない"; exit 1; }
    { echo "SEC_PER_STEP=$SPS"; echo "N_SAMPLES=${NS:-?}"; } > "$TR/bench.txt"
    rm -rf "$BENCH_OUT"; stamp "${SP}u15"
  else
    echo "★ ベンチ失敗。ログ: $P/logs/bench_$LEG.log"; exit 1
  fi
fi
source "$TR/bench.txt"
# ★ トレーナーが実際に数えたサンプル数と bal_epoch.py の換算が一致するか(ずれたら STEPS の根拠が崩れる)
if [ "$HAS_GROUPS" = 1 ] && [ "${N_SAMPLES:-?}" != "?" ] && [ "$N_SAMPLES" != "$EPOCH_STEPS" ]; then
  echo "★ 注意: トレーナーの学習サンプル $N_SAMPLES ≠ bal_epoch の換算 $EPOCH_STEPS。差 $((N_SAMPLES - EPOCH_STEPS))。"
  echo "   1 エポックはトレーナー側の値を正とする(BAL_STEPS 未指定なら置き換える)"
  [ -z "$BAL_STEPS" ] && { STEPS=$(echo "$N_SAMPLES * $BAL_EPOCHS / 1" | bc); STEPS=$(( (STEPS + ACCUM - 1) / ACCUM * ACCUM )); echo "STEPS=$STEPS" > "$TR/STEPS.txt"; }
fi
TRAIN_H=$(echo "$STEPS * $SEC_PER_STEP / 3600" | bc -l)
printf "  実測 %s 秒/step → 学習 %d step ≈ %.1f 時間 ≈ \$%.0f\n" "$SEC_PER_STEP" "$STEPS" "$TRAIN_H" "$(echo "$TRAIN_H * $RATE" | bc -l)"

# ===== u20: 学習 =====
RUN=$RUNS/${LEG}_s$SEED
FINAL=$RUN/ckpt_$STEPS
upload_ckpt() {  # upload_ckpt <ckpt dir> : runs/$LEG/ckpt_N.tar.zst.part_* へ(冪等)
  local d=$1 n; n=$(basename "$d")
  [ -f "$P/up_${LEG}_$n.ok" ] && return 0
  [ -s "$d/adapter_model.safetensors" ] && [ -s "$d/proprio_projector--150000_checkpoint.pt" ] || return 1
  hf_up_dir_tar "$d" "runs/$LEG/$n" && touch "$P/up_${LEG}_$n.ok"
}
if need "${SP}u20" "$FINAL/adapter_model.safetensors"; then
  say "u20 学習 $LEG seed=$SEED (steps=$STEPS batch=$BATCH accum=$ACCUM lr=$LR save-every=$BAL_SAVE_EVERY)"
  eta "$(printf '%.1f' "$TRAIN_H") 時間"
  LAST=$(ls -d "$RUN"/ckpt_* 2>/dev/null | sort -t_ -k2 -n | tail -1)
  if [ -n "$LAST" ] && [ "${BAL_RESTART:-0}" != 1 ]; then
    echo "★ 中間 ckpt が残っている: $LAST(前回中断)。train_oft_sft.py に再開機構は無い(optimizer 状態を保存しない)。"
    echo "   最初からやり直すなら BAL_RESTART=1 で再実行。ここでは学習を飛ばし、**ある ckpt だけ**評価に進む。"
  else
    [ -n "$LAST" ] && { echo "  BAL_RESTART=1 → $RUN を runs/${LEG}_s${SEED}_aborted_$(date +%m%d%H%M) に退避して最初から"; mv "$RUN" "${RUN}_aborted_$(date +%m%d%H%M)"; }
    guard_disk 30
    mkdir -p "$RUN"
    # ★ 長時間なので、出来た ckpt から順に HF へ退避する見張りを並走させる(Pod が死んでも曲線の材料は残る)
    ( while sleep 600; do
        for d in "$RUN"/ckpt_*; do
          [ -d "$d" ] || continue
          [ -f "$P/up_${LEG}_$(basename "$d").ok" ] && continue
          # 書き込み中を避ける: 最終ファイル(proprio)が 2 分以上前
          [ -s "$d/proprio_projector--150000_checkpoint.pt" ] && [ $(( $(date +%s) - $(stat -c %Y "$d/proprio_projector--150000_checkpoint.pt") )) -gt 120 ] \
            && upload_ckpt "$d" > "$P/logs/up_${SP}$(basename "$d").log" 2>&1 && echo "  [退避] $(basename "$d") → HF runs/$LEG/"
        done
        [ -f "$P/${SP}train_done" ] && break
      done ) &
    WATCH=$!
    rm -f "$P/${SP}train_done"
    PARC_CHUNK_STRIDE=$STRIDE PYTHONPATH="$KIT/oft" "$PY" "$KIT/oft/train_oft_sft.py" \
      --model "$ROOT/oft_model" --vendor "$VENDOR" --data "$DATA" --loader "$KIT/work" \
      --meta "$META" --out "$RUN" --steps "$STEPS" --save-every "$BAL_SAVE_EVERY" \
      --batch "$BATCH" --accum "$ACCUM" --lr "$LR" --seed "$SEED" \
      2>&1 | tee "$P/logs/train_$LEG.log" | grep -E "^step [0-9]*000/|保存|★|フレーム|学習サンプル|device"
    touch "$P/${SP}train_done"; wait $WATCH 2>/dev/null
    if [ -d "$FINAL" ]; then
      echo "  中間 ckpt: $(ls -d "$RUN"/ckpt_* | xargs -n1 basename | tr '\n' ' ')"
      stamp "${SP}u20"
    else
      echo "★ $FINAL が無い。ログ末尾:"; tail -15 "$P/logs/train_$LEG.log"
      echo "   (ディスク枯渇で保存失敗なら空きを作って BAL_RESTART=1。ある ckpt の評価だけなら再実行)"
    fi
  fi
fi

# ===== 評価の道具 =====
bake_model() {  # bake_model <step> → $ROOT/model_$LEG<step>(0 はベースへの symlink)。冪等
  local s=$1 m=$ROOT/model_$LEG$1 ck
  [ -e "$m/config.json" ] && return 0
  if [ "$s" = 0 ]; then ln -sfn "$ROOT/oft_model" "$m"; return 0; fi
  ck=$RUN/ckpt_$s
  [ -s "$ck/adapter_model.safetensors" ] || { echo "★ ckpt_$s が無い"; return 1; }
  guard_disk 20
  # eval_ckpt.sh と同じ: 同一アダプタを 2 回渡す(α/2 × 2 = Δ 1 回分 = 単体焼き込み)。レッグ soup と同じ経路
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/oft_model" --a "$ck" --b "$ck" \
    --vendor "$VENDOR" --out "$m" > "$P/logs/bake_${SP}$s.log" 2>&1 || { echo "★ 焼き込み失敗 ckpt_$s"; tail -5 "$P/logs/bake_${SP}$s.log"; rm -rf "$m"; return 1; }
  # ★ 提出物の検査と同じ: config.json の _name_or_path にビルドパスを残さない
  "$PY" - "$m/config.json" <<'EOF'
import json, sys
p = sys.argv[1]; cfg = json.load(open(p)); v = str(cfg.get("_name_or_path", ""))
if v.startswith("/") or "home" in v or "Users" in v or "workspace" in v:
    cfg["_name_or_path"] = "openvla-oft"; json.dump(cfg, open(p, "w"), indent=2)
EOF
  return 0
}
t12_eval() {  # t12_eval <step> <t2|t1r> <port>  → $RES/eval_$LEG<step>_<set>/DONE。box_chain の t12_eval と同じ seed/引数
  local s=$1 set=$2 port=$3 tf nt name model out
  name=${LEG}${s}_$set; model=$ROOT/model_$LEG$s; out=$ROOT/eval_$name
  case $set in t2) tf=t2_tasks.txt; nt=40;; t1r) tf=t1_ruler_tasks.txt; nt=90;; esac
  need "u60_$name" "$RES/eval_$name/DONE" || { echo "  [$name] 済み"; return 0; }
  echo "  [$name] 開始 $(date '+%H:%M') port $port ($tf × $EVAL_EPS ep)"
  envsim
  env PARC_OFT_MODEL="$model" PYTHONPATH="$VENDOR:$KIT/oft" \
    setsid "$PY" "$KIT/oft_gpu/oft_server_ab.py" --port "$port" > "$P/logs/srv12_$name.log" 2>&1 < /dev/null &
  local SRV=$!
  wait_http "http://127.0.0.1:$port/" "$P/logs/srv12_$name.log" 900 || { kill $SRV 2>/dev/null; return 1; }
  mkdir -p "$out"
  # ★ 再実行は既存 npz を「既にあり」で飛ばす=同じ ckpt の続きなので再開として正しい(ディレクトリ名が ckpt 別)
  env PARC_POLICY_URL="http://127.0.0.1:$port" PARC_EVAL=1 PARC_SEED0="$EVAL_SEED0" \
    PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$KIT/work/evalcfg/$tf" \
    PARC_OUT="$out" PARC_MODEL_PATH="$model" PARC_T1_TASKS_CSV="$P/t1csv/$name.csv" \
    "$PY" "$KIT/work/collect_dpo.py" "$EVAL_EPS" "$nt" > "$P/logs/eval_$name.log" 2>&1
  local rc=$?
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
  local n; n=$(ls "$out"/*.npz 2>/dev/null | wc -l)
  if [ "$rc" -eq 0 ] && [ "$n" -gt 0 ]; then
    touch "$out/DONE"; rm -rf "$RES/eval_$name"; cp -r "$out" "$RES/"; stamp "u60_$name"
    "$PY" - "$out" <<'EOF'
import glob, json, sys
import numpy as np
ok = n = col = 0
for f in glob.glob(sys.argv[1] + "/*.npz"):
    for e in json.loads(str(np.load(f, allow_pickle=True)["meta"]))["episodes"]:
        n += 1; ok += bool(e.get("success")) and not e.get("collided"); col += bool(e.get("collided"))
print(f"  → 成功 {ok}/{n} = {100*ok/max(n,1):.1f}%  衝突 {col}  ({len(glob.glob(sys.argv[1] + '/*.npz'))} タスク)")
EOF
  else
    echo "  ★ [$name] 空振り(rc=$rc npz=$n)。スタンプせず次回再実行。サーバログ末尾:"; tail -8 "$P/logs/srv12_$name.log"
    return 1
  fi
}
reuse_base_eval() {  # reuse_base_eval <t2|t1r>: LEG≠bal の step 0 は bal 側の eval_bal0_<set> があれば symlink で再利用(ベースは同じ重み)
  local sfx=$1; local src="$RES/eval_bal0_$sfx" dst="$RES/eval_${LEG}0_$sfx"   # ★ 同一 local 文で $set を参照すると set -u で unbound(9/6 実測)
  [ "$LEG" = bal ] && return 0
  [ -f "$dst/DONE" ] && return 0
  [ -f "$src/DONE" ] || return 0
  rm -rf "$dst"; ln -s "eval_bal0_$sfx" "$dst" && stamp "u60_${LEG}0_$sfx" && echo "  [${LEG}0_$sfx] bal の eval_bal0_$sfx を再利用(symlink)"
}
eval_lane() {  # eval_lane <lane i> <steps...>: 焼き込み → t2 → t1r → モデル削除(終点は zip 済みなので削除して良い)
  local i=$1; shift
  local port=$((EVAL_PORT0 + i)) s
  for s in "$@"; do
    bake_model "$s" || continue
    t12_eval "$s" t2 "$port"
    t12_eval "$s" t1r "$port"
    if [ -f "$RES/eval_${LEG}${s}_t2/DONE" ] && [ -f "$RES/eval_${LEG}${s}_t1r/DONE" ] && [ "$s" != 0 ]; then
      rm -rf "$ROOT/model_$LEG$s" "$ROOT/eval_${LEG}${s}_t2" "$ROOT/eval_${LEG}${s}_t1r"   # 結果は $RES に複製済み。焼き込み(15GB)を空ける
    fi
  done
}

# ===== u40: 終点の焼き込み(soup 無し・単体)+ 提出 zip =====
# ★ 評価する重みと提出する重みを同じビルドにする(LoRA マージはビット再現しない): zip はここで焼いた
#   model_bal$STEPS から作り、u60 の END 評価も同じディレクトリを使う。
if [ -s "$FINAL/adapter_model.safetensors" ]; then
  if need "${SP}u40" "$ZIPS/sub_$LEG.zip"; then
    say "u40 終点 ckpt_$STEPS 焼き込み + 提出 zip"; eta "15 分"
    guard_disk 40
    bake_model "$STEPS" || exit 1
    ROOT="$ROOT" KIT="$KIT" VENV="$VENV" bash "$KIT/oft_gpu/make_sub_zip.sh" "$ROOT/model_$LEG$STEPS" "$ZIPS/sub_$LEG.zip" 2>&1 | tail -6
    [ -s "$ZIPS/sub_$LEG.zip" ] && stamp "${SP}u40" || { echo "★ zip 失敗"; }
  fi
else
  echo "(終点 ckpt_$STEPS 無し → u40/u50 は飛ばす)"
fi

# ===== u50: 公式 tier1(終点 zip のみ。track1 / track2) =====
tier1() {  # tier1 <zip 名> <track>
  local z=$1 tr=$2 tag rc J NT; tag="tier1_${z}_${tr}"
  need "${tag}_v2" "$RES/$tag.json" || return 0
  [ -s "$ZIPS/$z.zip" ] || { echo "★ $z.zip が無い"; return 1; }
  [ -f "$FIN/evaluate.sh" ] || { echo "(finrepo 無し → tier1 スキップ)"; return 1; }
  say "u50 公式評価 $z / $tr"; eta "20〜40 分($TIER1_EPS ep/タスク)"
  # ★ 公式 evaluate.sh は zip を /tmp(=コンテナディスク 30GB)に 15GB 展開し、サーバ起動猶予が 120 秒。
  #   Runpod では /tmp が溢れるので展開先を /workspace に、猶予を採点環境と同じ 1200 秒にした複製で回す(差はその 2 点だけ)。
  mkdir -p "$ROOT/tmp"
  sed -e "s#SUBMISSION_DIR=\"/tmp/submission_\$\$\"#SUBMISSION_DIR=\"$ROOT/tmp/submission_\$\$\"#" \
      -e "s#^SERVER_TIMEOUT=120#SERVER_TIMEOUT=1200#" "$FIN/evaluate.sh" > "$FIN/evaluate_ws.sh"
  grep -q "$ROOT/tmp/submission_" "$FIN/evaluate_ws.sh" || { echo "★ evaluate.sh の展開先を書き換えられない(書式が変わった)"; return 1; }
  guard_disk 20
  envsim
  (cd "$FIN" && SERVER_PORT=8000 PATH="$VENV/bin:$PATH" \
    bash evaluate_ws.sh "$ZIPS/$z.zip" --n-episodes "$TIER1_EPS" --track "$tr" 2>&1 | tee "$P/logs/$tag.log" | tail -30)
  rc=$?
  J=$(grep -oE "/[^ ]*result[^ ]*\.json" "$P/logs/$tag.log" | tail -1)
  NT=0
  [ -n "$J" ] && [ -s "$J" ] && NT=$("$PY" - "$J" <<'PYEOF' 2>/dev/null || echo 0
import json, sys
d = json.load(open(sys.argv[1]))
def dig(x):
    if isinstance(x, dict):
        for k in ("n_tasks", "num_tasks", "task_num"):
            v = x.get(k)
            if isinstance(v, (int, float)) and v == int(v): return int(v)
        if isinstance(x.get("tasks"), (list, dict)): return len(x["tasks"])
        for v in x.values():
            n = dig(v)
            if n: return n
    elif isinstance(x, (list, tuple)):
        for v in x:
            n = dig(v)
            if n: return n
    return 0
print(dig(d))
PYEOF
)
  # ★ evaluate.sh はタスク 0 件でも rc=0(memory parc2026-evaluate-sh-lies-rc0)。件数が正のときだけ成功
  if [ "$rc" -eq 0 ] && [ -n "$J" ] && [ -s "$J" ] && [ "${NT:-0}" -gt 0 ]; then
    cp "$J" "$RES/$tag.json"; stamp "${tag}_v2"
    grep -oE "overall[^,}]*" "$RES/$tag.json" | head -3
  else
    echo "★ tier1 $tag 失敗(rc=$rc n_tasks=${NT:-0})。スタンプせず次回再実行"; cp "$P/logs/$tag.log" "$RES/$tag.failed.log" 2>/dev/null || true
  fi
}
if [ -s "$ZIPS/sub_$LEG.zip" ]; then tier1 "sub_$LEG" track2; tier1 "sub_$LEG" track1; fi   # 結果名 tier1_sub_$LEG_<track>.json

# ===== u60: 各 ckpt の対応評価 =====
say "u60 対応評価 $LEG (t2 40 / t1_ruler 90 × $EVAL_EPS ep、seed $EVAL_SEED0〜、レーン $BAL_EVAL_PAR、port $EVAL_PORT0〜)"
reuse_base_eval t2; reuse_base_eval t1r
STEP_LIST=""
for s in $BAL_EVAL_STEPS; do
  [ "$s" = END ] && s=$STEPS
  if [ "$s" = 0 ] || [ -s "$RUN/ckpt_$s/adapter_model.safetensors" ]; then STEP_LIST="$STEP_LIST $s"
  else echo "  (ckpt_$s 無し → 飛ばす)"; fi
done
echo "  評価する step:$STEP_LIST"
eta "ckpt あたり (160 + 360) 本 × 10〜20 秒 ≈ 1.5〜3 時間、÷ レーン数"
guard_disk $((BAL_EVAL_PAR * 16 + 5))
# 終点(zip と同ビルド)を先頭に、残りを round-robin でレーンへ
LANES=(); for i in $(seq 0 $((BAL_EVAL_PAR - 1))); do LANES[$i]=""; done
k=0
for s in $STEPS $STEP_LIST; do
  case " ${SEEN:-} " in *" $s "*) continue;; esac; SEEN="${SEEN:-} $s"
  [ "$s" = "$STEPS" ] && [ ! -s "$RUN/ckpt_$s/adapter_model.safetensors" ] && continue
  i=$((k % BAL_EVAL_PAR)); LANES[$i]="${LANES[$i]} $s"; k=$((k + 1))
done
PIDS=()
for i in $(seq 0 $((BAL_EVAL_PAR - 1))); do
  [ -n "${LANES[$i]}" ] || continue
  echo "  レーン $i (port $((EVAL_PORT0 + i))):${LANES[$i]}"
  eval_lane "$i" ${LANES[$i]} > "$P/logs/lane_eval_${SP}$i.log" 2>&1 &
  PIDS+=($!)
done
while :; do
  alive=0; for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && alive=1; done
  [ "$alive" = 1 ] || break
  sleep 600
  echo "--- $(date '+%H:%M') 経過 $(( ($(date +%s) - CHAIN_T0) / 60 )) 分 / 空き $(free_gb)GB ---"
  for i in $(seq 0 $((BAL_EVAL_PAR - 1))); do [ -f "$P/logs/lane_eval_${SP}$i.log" ] && tail -1 "$P/logs/lane_eval_${SP}$i.log" | sed "s/^/  lane$i: /"; done
done
for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && wait "$pid" 2>/dev/null; done
for i in $(seq 0 $((BAL_EVAL_PAR - 1))); do [ -f "$P/logs/lane_eval_${SP}$i.log" ] && { echo "--- lane $i ---"; grep -E "^\s+\[|→|★" "$P/logs/lane_eval_${SP}$i.log" | tail -20; }; done

# ===== u70: 曲線表 =====
say "u70 曲線表 ($LEG + 全レグ横並び ab_curve.md)"
"$PY" "$KIT/oft_gpu/bal_curve.py" --res "$RES" --leg "$LEG" --out "$RES/${LEG}_curve.md" --ab "$RES/ab_curve.md" \
  --title "$([ "$MIX_LEG" = bal ] && echo "$LEG(cap $BAL_CAP, cats ${BAL_CATS:-全 7}, 1 epoch=$EPOCH_STEPS step, STEPS=$STEPS)" || echo "$LEG(mix $MIX_LEG: dpo_data + pool_pi05, stride $STRIDE, STEPS=$STEPS)")" || true

# ===== u90: 退避 =====
say "u90 HF へ退避 ($HF_PAYLOAD runs/$LEG/)"; eta "アダプタ 1 本 数百 MB × ckpt 数 + 結果。zip は 15GB"
for d in "$RUN"/ckpt_*; do
  [ -d "$d" ] || continue
  upload_ckpt "$d" && echo "  $(basename "$d"): 退避済み" || echo "  ★ $(basename "$d") 退避失敗(再実行で再試行)"
done
if need "${SP}u90_res" "$P/up_${SP}results.ok"; then
  if [ "$LEG" = bal ]; then
    tar --zstd -cf "$STG/${LEG}_results.tar.zst" -C "$P" results logs t1csv 2>/dev/null
  else
    # このレグの分だけ(bal の評価 npz 十数 GB を二重に上げない)。eval_${LEG}0_* が bal への symlink なら -h で実体を入れる
    tar --zstd -h -cf "$STG/${LEG}_results.tar.zst" -C "$P" \
      $(cd "$P" && ls -d results/${LEG}_* results/eval_${LEG}[0-9]* results/tier1_sub_${LEG}_* results/ab_curve.md 2>/dev/null) logs t1csv 2>/dev/null
  fi
  hf_up "$STG/${LEG}_results.tar.zst" "runs/$LEG/${LEG}_results.tar.zst" && \
  for f in ${LEG}_curve.md ab_curve.md ${LEG}_mix.md ${LEG}_epoch.json; do [ -f "$RES/$f" ] && hf_up "$RES/$f" "runs/$LEG/$f"; done && \
  { hf_up "$TR/bench.txt" "runs/$LEG/bench.txt"; hf_up "$TR/STEPS.txt" "runs/$LEG/STEPS.txt"; touch "$P/up_${SP}results.ok"; stamp "${SP}u90_res"; }
  rm -f "$STG/${LEG}_results.tar.zst"
fi
if [ "$BAL_UP_ZIP" = 1 ] && [ -s "$ZIPS/sub_$LEG.zip" ] && need "${SP}u90_zip" "$P/up_${SP}zip.ok"; then
  echo "  提出 zip を分割アップロード(15GB、最後に 1 回)"
  rm -f "$STG"/sub_$LEG.zip.part_* ; split -b 2000m -d "$ZIPS/sub_$LEG.zip" "$STG/sub_$LEG.zip.part_" && \
  (cd "$STG" && sha256sum sub_$LEG.zip.part_* > sub_$LEG.zip.sha256) && \
  "$PYPI" - "$STG" "$LEG" <<'EOF' && { touch "$P/up_${SP}zip.ok"; stamp "${SP}u90_zip"; }
import sys, os, glob
from huggingface_hub import HfApi
stg, leg = sys.argv[1], sys.argv[2]; repo = os.environ["HF_PAYLOAD"]; api = HfApi()
z = f"sub_{leg}.zip"
files = sorted(glob.glob(os.path.join(stg, z + ".part_*"))) + [os.path.join(stg, z + ".sha256")]
for f in files:
    print(f"   upload runs/{leg}/" + os.path.basename(f), f"{os.path.getsize(f)/1e9:.2f}GB", flush=True)
    api.upload_file(path_or_fileobj=f, path_in_repo=f"runs/{leg}/" + os.path.basename(f), repo_id=repo, repo_type="dataset")
print("   OK:", len(files), f"files  復元: cat {z}.part_* > {z} && sha256sum -c {z}.sha256")
EOF
  rm -f "$STG"/sub_$LEG.zip.part_*
fi

# ===== u99 =====
say "u99 完了"
cat "$RES/${LEG}_curve.md" 2>/dev/null | head -40 || true
[ -f "$RES/ab_curve.md" ] && { echo; head -30 "$RES/ab_curve.md"; }
echo "結果: $RES (${LEG}_curve.md / ab_curve.md / ${LEG}_mix.md / ${LEG}_epoch.json / eval_${LEG}*_{t2,t1r} / tier1_sub_${LEG}_*.json) / ckpt: $RUN / zip: $ZIPS/sub_$LEG.zip"
echo "★ ここで Pod を停止する(課金停止)。RUNPOD.md「終了」: /workspace を残すなら stop(ボリューム課金)、HF の runs/$LEG/ を確認したら terminate"
