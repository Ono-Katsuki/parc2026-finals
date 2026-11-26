#!/bin/bash
# Runpod の GPU Pod(RTX PRO 6000 Blackwell 96GB / CUDA 13.0)で、π₀.₅ と OpenVLA-OFT の 2 サーバを立て、
# LIBERO-plus の T2 カテゴリ(Objects Layout / Camera Viewpoints / Sensor Noise)でロールアウトを集め、
# npz プールを HF 私設 dataset(katsukiono/parc2026-box, data/)へ退避するチェーン。手順書は oft_gpu/RUNPOD.md。
#
#   HF_PAYLOAD=katsukiono/parc2026-box bash /workspace/parc/kit/oft_gpu/runpod_collect.sh 2>&1 | tee -a /workspace/parc/state/chain.log
#   (初回だけ kit が無いので: mkdir -p /workspace/parc/kit && <kit を展開> → RUNPOD.md「起動」を参照)
#
# ステージ(スタンプ AND 成果物の実在で再開可能。Pod を stop→start しても /workspace 側は残る):
#   r01 前提確認(GPU / ディスク / HF トークン)          見込み 1 分
#   r02 kit 取得(code/kit.tar.zst)                          1 分
#   r03 LIBERO-plus コード + アセット(9.4GB)               10 分
#   r04 venv_parc(LIBERO + OFT: box_setup.sh)              15 分
#   r05 venv_pi(π₀.₅: transformers 5.5.4)                 10 分
#   r06 重み取得(OFT 15GB + π 7GB。両方公開)              10 分
#   r07 サーバ起動(OFT :8200 / π :8300)+ 疎通 1 本         5 分
#   r08 収集(教師 × カテゴリ。2 レーン並列)                3〜6 時間(成功率と並列数で変わる)
#   r09 集計                                                 1 分
#   r10 HF へ退避(2GB 分割 tar)                             15〜30 分
#   r11 サーバ停止                                           —
#   合計の目安 4.5〜8 時間 × X ドル/h ≈ X ドル(ストレージ別)。各 say でここまでの経過と $ を出す。
#
# 収集の設計(ユーザー決定 2026-09-05):
#   | カテゴリ          | 教師        | 目標(成功 ∧ 非衝突 ∧ 非時間切れ) |
#   | Objects Layout    | π₀.₅ / OFT | 各 750                            |
#   | Camera Viewpoints | OFT         | 700                               |
#   | Sensor Noise      | OFT / π₀.₅ | 各 400                            |
#   物差し(evalcfg/t2_tasks.txt 40 / t1_ruler_tasks.txt / eval7)と同じ task_id は使わない。
#   既存 pool_oft(Camera/Sensor)・pool_t2boost(Sensor) の task_id は id 一致で除外(rp_pick_tasks.py --dedupe)。
#   選抜(jerk 層化・重複除去)は収集時にはせず、後段の make_mix.py --leg bal に任せる(bal は既に持っている)。
#   ここでは成功も失敗も全部 npz に残す(失敗は DPO の棄却側に使える)。
#
# 箱(box_chain.sh)との違い: parc-home-sync は無い → 退避は HF upload。$HOME は揮発 → 全部 /workspace。
#   sudo は無い(root)。python3.10 は uv で入れる。トークンは環境変数 HF_TOKEN か huggingface-cli login。
set -uo pipefail

# ===== 設定 =====
export HF_PAYLOAD=${HF_PAYLOAD:-katsukiono/parc2026-box}
OFT_REPO=${OFT_REPO:-Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata}
PI_REPO=${PI_REPO:-lerobot/pi05_libero_finetuned_v044}
export ROOT=${ROOT:-/workspace/parc}
KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus
VENV=${VENV:-/workspace/venv_parc}; PY=$VENV/bin/python          # LIBERO + OFT(fork transformers は vendor)
VPI=${VPI:-/workspace/venv_pi}; PYPI=$VPI/bin/python             # π₀.₅(transformers 5.5.4)+ HF up/download
VBOOT=/workspace/venv_boot; PYBOOT=$VBOOT/bin/python              # 取得専用(huggingface_hub だけ)
P=$ROOT/state; ST=$P/stamps; RES=$P/results; POOLS=$ROOT/pools; STG=$ROOT/stage
export HF_HOME=${HF_HOME:-/workspace/hf}; export HF_HUB_CACHE=$HF_HOME
export MPLBACKEND=Agg
RATE=${RATE:-2.09}                      # $/h(RTX PRO 6000 Blackwell Server Edition。ユーザー確認済み)
EP=${EP:-4}; SEED0=${SEED0:-42}         # 既存 pool_oft と同じ(seed 42-45 / 4 本)
MAX_STEPS=${MAX_STEPS:-300}
RP_TGT_OFT_OBJECTS=${RP_TGT_OFT_OBJECTS:-750}; RP_TGT_PI_OBJECTS=${RP_TGT_PI_OBJECTS:-750}
RP_TGT_OFT_CAMERA=${RP_TGT_OFT_CAMERA:-700}
RP_TGT_OFT_NOISE=${RP_TGT_OFT_NOISE:-400};     RP_TGT_PI_NOISE=${RP_TGT_PI_NOISE:-400}
RP_RATE_EST=${RP_RATE_EST:-0.5}         # 初回の成功率見込み(1 パス後は実測に置き換える)
RP_EXCL_BASE=${RP_EXCL_BASE:-0}         # 1 なら物差しと基タスクが同じものも落とす(Camera 40→24 種、Sensor 40→11 種に減る)
RP_MIN_FREE_GB=${RP_MIN_FREE_GB:-120}   # r01 で要求する /workspace の空き
OFT_PORT=8200; PI_PORT=8300
mkdir -p "$P" "$ST" "$RES" "$POOLS" "$STG" "$P/t1csv" "$P/logs"
CHAIN_T0=$(date +%s)                    # 経過と $ は「この実行」の分。Pod 全体の課金は Runpod の Billing で見る

# 並列 sim 本数。sim 1 本 ≈ 1.5 コア(MuJoCo + JPEG + HTTP)、サーバ 2 本で 2 コア。GPU は 22GB(OFT 15 + π 7)+
# 推論のバッチ 1 なので 96GB に対して余裕があり、律速は CPU コア数と「1 サーバを何本の sim が待つか」。
# 推論 1 チャンク(OFT 8 步 / π 10 步)が数十 ms、sim 8〜10 步が ~100ms なので 1 サーバに 3〜4 本で飽和する見込み。
NPROC=$(nproc 2>/dev/null || echo 8)
RP_NSIM=${RP_NSIM:-$(( (NPROC - 2) / 3 ))}; [ "$RP_NSIM" -lt 2 ] && RP_NSIM=2; [ "$RP_NSIM" -gt 3 ] && RP_NSIM=3   # サーバ数=VRAM で頭打ち
RP_NSIM_OFT=${RP_NSIM_OFT:-$RP_NSIM}; RP_NSIM_PI=${RP_NSIM_PI:-$RP_NSIM}

say() { local el; el=$(( $(date +%s) - CHAIN_T0 ))
        echo -e "\n########## $(date '+%m/%d %H:%M') $* ##########"
        printf "  経過 %d 分 ≈ \$%.2f (@\$%s/h)\n" $((el / 60)) "$(echo "$el * $RATE / 3600" | bc -l)" "$RATE"
        df -h /workspace 2>/dev/null | tail -1 | awk '{print "  disk /workspace: avail", $4}'
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | awk '{print "  gpu:", $0}'; }
eta() { echo "  見込み: $*"; }
stamp() { touch "$ST/$1"; }
need() { [ -f "$ST/$1" ] && [ -e "$2" ] && return 1 || return 0; }   # 0=やる
free_gb() { df -Pm /workspace 2>/dev/null | tail -1 | awk '{print int($4/1024)}'; }
guard_disk() { local f; f=$(free_gb); [ "${f:-0}" -ge "${1:-20}" ] || { echo "★ /workspace の空き ${f}GB < ${1:-20}GB。中断"; exit 1; }; }
envsim() { export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
                  PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"; }
wait_http() {  # wait_http <url> <logfile> [秒]
  local i; for i in $(seq 1 "$(( ${3:-300} / 5 ))"); do
    curl -s -o /dev/null "$1" && return 0
    grep -q "Traceback" "$2" 2>/dev/null && { echo "★ サーバ起動失敗"; tail -15 "$2"; return 1; }
    sleep 5; done; echo "★ サーバ待ちタイムアウト"; tail -15 "$2"; return 1; }
fetch() {  # fetch <repo内パス> <展開先> ; tar は展開後に削除(payload を残さない)
  local rel=$1 dst=$2 f
  f=$("$PYBOOT" - "$rel" <<EOF
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("$HF_PAYLOAD", sys.argv[1], repo_type="dataset", local_dir="$ROOT/payload"))
EOF
) || return 1
  mkdir -p "$dst"; tar --zstd --no-same-owner -xf "$f" -C "$dst" 2>> "$P/untar_err.log" || return 1; rm -f "$f"; }
mkvenv() {  # mkvenv <dir> : python3.10 を優先(box と同じ。sim 依存の実績があるのは 3.10)。uv が管理版を落とす
  local d=$1
  [ -x "$d/bin/python" ] && return 0
  if command -v uv >/dev/null; then uv venv --python 3.10 --seed "$d" && return 0; fi
  command -v python3.10 >/dev/null && python3.10 -m venv "$d" && return 0
  echo "(python3.10 が無い → 既定の python3 $(python3 --version 2>&1) で作る。sim 依存が入らなければ RUNPOD.md の deadsnakes を見る)"
  python3 -m venv "$d"
}

# ===== r01: 前提確認 =====
for t in zstd curl bc; do   # say が bc を使うので最初に(apt は root。sudo は無い)
  command -v $t >/dev/null || { echo "  $t を入れる"; { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $t; } >/dev/null 2>&1; }
done
say "r01 前提確認"; eta "1 分"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || { echo "★ nvidia-smi が無い。GPU Pod ではない"; exit 1; }
"$PYBOOT" -c "import huggingface_hub" 2>/dev/null || { mkvenv "$VBOOT" || exit 1; "$VBOOT/bin/pip" install -q huggingface_hub || exit 1; }
[ -f "$ST/r01_disk" ] || { guard_disk "$RP_MIN_FREE_GB"; stamp r01_disk; }
# HF トークン: 値には触らない。huggingface_hub が読める状態(環境変数 HF_TOKEN か ~/.cache/huggingface/token)かだけ見る。
# ★ Runpod の Pod 環境変数(テンプレート/Secrets)は PID 1 に入り、SSH のシェルには**継承されない**。
if ! "$PYBOOT" - <<'EOF'
from huggingface_hub import HfApi
try:
    HfApi().whoami(); print("  HF 認証 OK")
except Exception as e:
    raise SystemExit(f"NG: {type(e).__name__}")
EOF
then
  cat <<'MSG'
★ HF トークンが読めない。私設リポ(kit/アセット/退避)に必要。次のどちらかをしてから再実行:
   a) SSH で:  export HF_TOKEN=<token>     (Pod に Secret を渡した場合は PID 1 にだけ入っている:
                                            export HF_TOKEN=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^HF_TOKEN=//p') )
   b) huggingface-cli login  (~/.cache/huggingface/token に置く。$HOME は Pod 再作成で消えるので毎回)
MSG
  exit 1
fi

# ===== r02: kit =====
if need r02 "$KIT/work/collect_dpo.py"; then
  say "r02 kit 取得 (code/kit.tar.zst)"; eta "1 分"
  fetch code/kit.tar.zst "$KIT" || { echo "★ kit の取得失敗(Mac で bash oft_gpu/pack_payload.sh kit を先に)"; exit 1; }
  stamp r02
fi
for f in work/collect_dpo.py compe/t1/register.py work/evalcfg/tc.json work/evalcfg/t2_tasks.txt \
         work/evalcfg/t1_ruler_tasks.txt work/evalcfg/t2boost_tasks.txt work/evalcfg/rp_exclude_pool_oft.txt \
         work/evalcfg/rp_exclude_pool_t2boost.txt oft_gpu/rp_pick_tasks.py oft_gpu/rp_tally.py oft_gpu/box_setup.sh \
         finals_sub/policy_server.py finals_sub/vendor finals_sub/model_weights/hf_cache \
         finals_pi/policy_server.py finals_pi/vendor finals_pi/model_weights/hf_cache finals_pi/requirements.txt \
         oft/requirements.no-torch-pin.txt pipeline/remote_policy.py work/repack/vendor; do
  [ -e "$KIT/$f" ] || { echo "★ kit に $f が無い(古い kit。Mac で pack_payload.sh kit を上げ直す)"; exit 1; }
done
grep -q "PARC_POLICY_PROTO" "$KIT/work/collect_dpo.py" || { echo "★ kit の collect_dpo.py が official プロトコル未対応(古い kit)"; exit 1; }
grep -q "PARC_T1_TASKS_CSV" "$KIT/compe/t1/register.py" || { echo "★ kit の register.py が並列非対応(古い kit)"; exit 1; }

# ===== r03: LIBERO-plus コード + アセット =====
if need r03_lp "$LP/libero/libero/__init__.py"; then
  say "r03 LIBERO-plus コード取得"; eta "1 分"
  fetch code/libero_code.tar.zst "$LP" || exit 1; stamp r03_lp
fi
[ -d "$LP/libero/libero/init_files/libero_newobj" ] || { echo "★ init_files/libero_newobj が無い(Objects Layout の init)。libero_code.tar.zst を確認"; exit 1; }
ASSETS="$LP/libero/libero/assets"
ASSET_MB=$(du -sm "$ASSETS" 2>/dev/null | cut -f1)
if need r03_assets "$ASSETS/textures" || [ "${ASSET_MB:-0}" -lt 1000 ]; then
  say "r03 LIBERO アセット取得 (assets/libero_assets.tar.zst 9.4GB)"; eta "10 分"
  guard_disk 40
  rm -rf "$ASSETS"
  fetch assets/libero_assets.tar.zst "$LP/libero/libero" || { echo "★ アセット展開失敗"; tail -3 "$P/untar_err.log"; exit 1; }
  stamp r03_assets
fi
echo "  アセット: $(du -sh "$ASSETS" | cut -f1)"

# ===== r04: venv_parc(LIBERO + OFT) =====
# box_setup.sh をそのまま呼ぶ。Runpod で違う所は先に潰す:
#   - sudo が無い → EGL vendor json を root で先に書く(box_setup は存在すれば触らない)
#   - アセットは r03 で入れた(box_setup の DL 分岐に入らない)
#   - ~/.libero/config.yaml は $HOME(揮発)に書かれる → 毎回書き直す(下の LIBERO 設定)
#   - venv は uv の python3.10 で先に作る(box_setup は $PY があれば作らない)
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || \
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
mkdir -p "$HOME/.libero"
cat > "$HOME/.libero/config.yaml" <<CFGEOF
assets: $LP/libero/libero/assets
bddl_files: $LP/libero/libero/bddl_files
benchmark_root: $LP/libero/libero
datasets: $LP/datasets
init_states: $LP/libero/libero/init_files
CFGEOF
if need r04 "$VENV/rp_ok"; then
  say "r04 venv_parc (box_setup.sh)"; eta "15 分(torch cu130 3GB + sim 依存 + 描画ベンチ)"
  mkvenv "$VENV" || exit 1
  # ★ Runpod の pytorch イメージには glvnd の EGL ディスパッチ(libEGL.so.1)が無く mujoco が
  #   'NoneType' has no attribute 'eglQueryString' で死ぬ(9/5 実測。libEGL_nvidia.so.0 だけある)。
  #   robosuite の termcolor も requirements に無い。box_setup の前に入れる
  apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > "$P/logs/apt.log" 2>&1 || echo "(apt 一部失敗: $P/logs/apt.log)"
  VENV="$VENV" ROOT="$ROOT" HF_PAYLOAD="$HF_PAYLOAD" bash "$KIT/oft_gpu/box_setup.sh" || { echo "★ box_setup.sh 失敗"; exit 1; }
  # official プロトコル(pipeline.remote_policy)に msgpack が要る。box_setup の pin 復元は触らない
  "$VENV/bin/pip" install -q msgpack requests || exit 1
  "$PY" -c "import msgpack, requests, mujoco, robosuite; print('  msgpack/requests OK')" || exit 1
  touch "$VENV/rp_ok"; stamp r04
fi

# ===== r05: venv_pi(π₀.₅。pi_chain.sh の p01 と同じ) =====
if need r05 "$VPI/pi_ok"; then
  say "r05 venv_pi (transformers 5.5.4 系)"; eta "10 分"
  mkvenv "$VPI" || exit 1
  "$VPI/bin/pip" install -q --upgrade pip
  "$VPI/bin/pip" install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 \
    || "$VPI/bin/pip" install -q torch==2.11.0 torchvision==0.26.0
  grep -viE "^(torch|torchvision)" "$KIT/finals_pi/requirements.txt" > "$P/req_pi.txt"
  "$VPI/bin/pip" install -q -r "$P/req_pi.txt" || exit 1
  "$PYPI" - <<'EOF' || exit 1
import torch, transformers, safetensors, msgpack
assert torch.cuda.is_available(), "★ CUDA が見えない"
assert transformers.__version__ == "5.5.4", transformers.__version__
print("  torch", torch.__version__, "|", torch.cuda.get_device_name(0), "| transformers", transformers.__version__)
EOF
  touch "$VPI/pi_ok"; stamp r05
fi

# ===== r06: 重み(両方公開。トークン不要だが、あれば使われる) =====
if need r06_oft "$ROOT/oft_model/config.json"; then
  say "r06 OFT ベース取得 ($OFT_REPO, 15GB)"; eta "5〜10 分"; guard_disk 40
  "$PYPI" - <<EOF || exit 1
from huggingface_hub import snapshot_download
snapshot_download("$OFT_REPO", local_dir="$ROOT/oft_model")
EOF
  ls "$ROOT/oft_model"/*_checkpoint.pt >/dev/null 2>&1 || { echo "★ *_checkpoint.pt(action_head/proprio_projector)が無い"; exit 1; }
  stamp r06_oft
fi
if need r06_pi "$ROOT/pi_base/policy/config.json"; then
  say "r06 π₀.₅ ベース取得 ($PI_REPO, 7GB)"; eta "5 分"; guard_disk 20
  "$PYPI" - <<EOF || exit 1
from huggingface_hub import snapshot_download
snapshot_download("$PI_REPO", local_dir="$ROOT/pi_base/policy")
EOF
  stamp r06_pi
fi
"$PYPI" - "$ROOT/oft_model" "$ROOT/pi_base/policy" <<'EOF'
import hashlib, glob, os, sys
# collect_dpo._model_fingerprint と同じ方式(shards+head/8MBx2/v2)。npz の meta と照合できる
for mp in sys.argv[1:]:
    parts = sorted(glob.glob(os.path.join(mp, "*.safetensors"))) + sorted(glob.glob(os.path.join(mp, "*_checkpoint.pt")))
    h = hashlib.sha256()
    for f in parts:
        sz = os.path.getsize(f); h.update(f"{os.path.basename(f)}:{sz}|".encode())
        with open(f, "rb") as fh:
            h.update(fh.read(8 << 20))
            if sz > 16 << 20:
                fh.seek(-(8 << 20), os.SEEK_END); h.update(fh.read())
    print(f"  {os.path.basename(mp):12} sha256_head {h.hexdigest()[:16]}  ({len(parts)} files)")
EOF

# ===== r07: サーバ起動(スタンプでなく /health で判定。Pod 再起動後も走る) =====
start_oft() {  # start_oft <i>  → ポート OFT_PORT+i。★ policy_server は状態(_chunk/_blend/reset)を持つので 1 サーバ 1 クライアント
  local i=${1:-0} port=$((OFT_PORT + ${1:-0})) srv=$ROOT/srv_oft_${1:-0}
  curl -s -o /dev/null "http://127.0.0.1:$port/health" && { echo "  OFT サーバ #$i は起動済み"; return 0; }
  rm -rf "$srv"; mkdir -p "$srv/model_weights/policy"
  cp "$KIT/finals_sub/policy_server.py" "$srv/"; ln -s "$KIT/finals_sub/vendor" "$srv/vendor"
  for f in "$ROOT/oft_model"/*; do case $f in *_checkpoint.pt) ln -s "$f" "$srv/model_weights/";;
                                              *) ln -s "$f" "$srv/model_weights/policy/";; esac; done
  ln -s "$KIT/finals_sub/model_weights/hf_cache" "$srv/model_weights/hf_cache"
  envsim
  # ★ setsid + </dev/null: SSH が切れても死なない(Runpod の作法)。PID は state に置く
  setsid "$PY" "$srv/policy_server.py" --port "$port" --host 127.0.0.1 > "$P/logs/srv_oft_$i.log" 2>&1 < /dev/null &
  echo $! > "$P/srv_oft_$i.pid"
  wait_http "http://127.0.0.1:$port/health" "$P/logs/srv_oft_$i.log" 600 || return 1
  # fork でない transformers に解決すると無音で 71%→28% に縮退する。起動ログで vendor と SDPA を確認
  grep -iE "sdpa|attn_implementation|Moo Jin|vendor" "$P/logs/srv_oft_$i.log" | head -3
  grep -qiE "error|not found|missing" "$P/logs/srv_oft_$i.log" && { echo "★ OFT サーバログに error。要確認:"; grep -iE "error|not found|missing" "$P/logs/srv_oft_$i.log" | head -5; }
  return 0
}
start_pi() {  # start_pi <i> → ポート PI_PORT+i
  local i=${1:-0} port=$((PI_PORT + ${1:-0})) srv=$ROOT/srv_pi_${1:-0}
  curl -s -o /dev/null "http://127.0.0.1:$port/health" && { echo "  π サーバ #$i は起動済み"; return 0; }
  rm -rf "$srv"; mkdir -p "$srv/model_weights"
  cp "$KIT/finals_pi/policy_server.py" "$srv/"; ln -s "$KIT/finals_pi/vendor" "$srv/vendor"
  ln -s "$ROOT/pi_base/policy" "$srv/model_weights/policy"
  ln -s "$KIT/finals_pi/model_weights/hf_cache" "$srv/model_weights/hf_cache"
  # ★ PARC_IMGFIX=1 必須(正面/手首の配線。既定は AUTOFIX が劣化時しか発動せず clean 場面で壊れたまま)
  # ★ トークナイザ(google/paligemma-3b-pt-224)は kit 同梱の hf_cache から。サーバは offline で探すので HF_HOME を向ける(Mac の chain と同じ。9/5 に踏んだ)
  PARC_IMGFIX=1 HF_HOME="$KIT/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$KIT/finals_pi/model_weights/hf_cache" \
    setsid "$PYPI" "$srv/policy_server.py" --port "$port" --host 127.0.0.1 > "$P/logs/srv_pi_$i.log" 2>&1 < /dev/null &
  echo $! > "$P/srv_pi_$i.pid"
  wait_http "http://127.0.0.1:$port/health" "$P/logs/srv_pi_$i.log" 600 || return 1
  # ★ 高速ローダは *.safetensors を無言で読む。fallback 文言が出たら乱数モデル(0/100 の前科)
  if grep -q "without loading pretrained weights\|Could not load state dict" "$P/logs/srv_pi_$i.log"; then
    echo "★ π サーバ #$i が重みを読めていない(乱数モデル)。収集しない"; tail -8 "$P/logs/srv_pi_$i.log"; return 1; fi
  grep -q "IMGFIX\|imgfix\|image=正面" "$P/logs/srv_pi_$i.log" || echo "  (ログに IMGFIX の表示無し。PARC_IMGFIX=1 は環境変数で渡している)"
  return 0
}
stop_servers() { local f; for f in "$P"/srv_oft_*.pid "$P"/srv_pi_*.pid; do [ -s "$f" ] && { kill "$(cat "$f")" 2>/dev/null; rm -f "$f"; }; done
                 pkill -f "srv_oft_[0-9]*/policy_server.py" 2>/dev/null; pkill -f "srv_pi_[0-9]*/policy_server.py" 2>/dev/null; true; }
say "r07 サーバ起動 (OFT :$OFT_PORT / π :$PI_PORT)"; eta "5 分(重み読込 15GB + 7GB)"
# ★ 1 サーバ 1 クライアント: 収集器の本数ぶんサーバを立てる(OFT 15GB / π 7GB ずつ VRAM を使う。96GB で 3+3 が上限目安)
for _i in $(seq 0 $((RP_NSIM_OFT - 1))); do start_oft "$_i" || { echo "★ OFT サーバ #$_i 起動失敗"; exit 1; }; done
for _i in $(seq 0 $((RP_NSIM_PI - 1)));  do start_pi  "$_i" || { echo "★ π サーバ #$_i 起動失敗"; exit 1; }; done

# 収集 1 本(collect_dpo.py + official プロトコル)。共通の環境変数はここに集める
collect_one() {  # collect_one <teacher oft|pi> <port> <taskfile> <outdir> <tag> <log>
  local teacher=$1 port=$2 tf=$3 out=$4 tag=$5 log=$6 model repo
  case $teacher in oft) model=$ROOT/oft_model; repo=$OFT_REPO;; pi) model=$ROOT/pi_base/policy; repo=$PI_REPO;; esac
  envsim
  env PARC_POLICY_URL="http://127.0.0.1:$port" PARC_POLICY_PROTO=official \
      PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$tf" PARC_TASKS_LENIENT=1 \
      PARC_OUT="$out" PARC_SEED0="$SEED0" PARC_MAX_STEPS="$MAX_STEPS" \
      PARC_MODEL_PATH="$model" PARC_MODEL_ID="$repo" PARC_T1_TASKS_CSV="$P/t1csv/$tag.csv" \
      "$PY" "$KIT/work/collect_dpo.py" "$EP" 100000 > "$log" 2>&1
}
# 疎通: 各サーバで 1 タスク × 1 本(Objects の先頭)。npz が出来て「成功/失敗/衝突」の行が出れば OK
if need r07_smoke "$P/smoke.ok"; then
  grep -m1 "_add_\|_level" "$KIT/work/evalcfg/t2boost_tasks.txt" > "$P/smoke_task.txt"
  for t in oft pi; do
    port=$OFT_PORT; [ $t = pi ] && port=$PI_PORT
    rm -rf "$ROOT/smoke_$t"
    (EP=1; collect_one $t $port "$P/smoke_task.txt" "$ROOT/smoke_$t" "smoke_$t" "$P/logs/smoke_$t.log")
    ls "$ROOT/smoke_$t"/*.npz >/dev/null 2>&1 || { echo "★ 疎通失敗($t)。ログ末尾:"; tail -20 "$P/logs/smoke_$t.log"; exit 1; }
    grep -E "成功|失敗|衝突|秒/本" "$P/logs/smoke_$t.log" | tail -2
  done
  touch "$P/smoke.ok"; stamp r07_smoke
fi

# ===== r08: 収集 =====
# ランク表(rp_pick_tasks.py)の先頭から K 件ずつ切って NSIM 本に分け、成功本数が目標に届くまで進める。
# K = ceil((目標−既得)/(EP×成功率見込み))。成功率見込みは 1 パス後にプール実測へ置き換える。
run_job() {  # run_job <teacher> <"カテゴリ名"> <key objects|camera|noise> <目標> <port> <nsim>
  local teacher=$1 cat=$2 key=$3 target=$4 port=$5 nsim=$6
  local pool=$POOLS/pool_rp_${teacher}_${key} rank=$P/rank_${teacher}_${key}.txt cur=$P/cursor_${teacher}_${key}
  local done=$P/r08_${teacher}_${key}.done
  need "r08_${teacher}_${key}" "$done" || { echo "[$teacher/$key] 済み: $(cat "$done")"; return 0; }
  mkdir -p "$pool"
  if [ ! -s "$rank" ]; then
    local dd=() ; local eb=$RP_EXCL_BASE ; local must=()
    case $key in
      objects) must=(--must "$KIT/work/evalcfg/t2boost_tasks.txt") ;;
      camera)  dd=(--dedupe "$KIT/work/evalcfg/rp_exclude_pool_oft.txt") ;;
      noise)   [ $teacher = oft ] && dd=(--dedupe "$KIT/work/evalcfg/rp_exclude_pool_oft.txt") \
                                  || dd=(--dedupe "$KIT/work/evalcfg/rp_exclude_pool_t2boost.txt") ;;
    esac
    "$PY" "$KIT/oft_gpu/rp_pick_tasks.py" --tc "$KIT/work/evalcfg/tc.json" --cat "$cat" \
      --exclude "$KIT/work/evalcfg/t2_tasks.txt" --exclude "$KIT/work/evalcfg/t1_ruler_tasks.txt" \
      --exclude-csv "$KIT/work/eval7/eval_set_7cat.csv" --exclude-csv "$KIT/work/eval7/eval_set_7cat_confirm.csv" \
      --exclude-csv "$KIT/work/eval7/eval_set_noise_strat.csv" --exclude-base "$eb" "${dd[@]}" "${must[@]}" \
      --out "$rank" 2>&1 | tee "$P/logs/rank_${teacher}_${key}.txt"
    [ -s "$rank" ] || { echo "★ [$teacher/$key] ランク表が空"; return 1; }
  fi
  local total; total=$(grep -c . "$rank")
  local c; c=$(cat "$cur" 2>/dev/null || echo 0)
  local have eps files rate take pass=0
  read -r have eps files < <("$PY" "$KIT/oft_gpu/rp_tally.py" --pool "$pool" --cat "$cat" --brief)
  echo "[$teacher/$key] 目標 $target / 既得 $have (eps $eps, files $files) / ランク $c/$total 消費"
  while [ "$have" -lt "$target" ] && [ "$c" -lt "$total" ]; do
    pass=$((pass + 1))
    [ "$(free_gb)" -ge 15 ] || { echo "★ [$teacher/$key] 空き $(free_gb)GB < 15GB。収集を止める"; return 1; }
    rate=$RP_RATE_EST
    [ "${eps:-0}" -ge 40 ] && rate=$(echo "scale=3; $have / $eps" | bc -l) && { [ "$(echo "$rate < 0.05" | bc -l)" = 1 ] && rate=0.05; }
    take=$(echo "($target - $have) / ($EP * $rate) + 0.999" | bc -l | cut -d. -f1); take=${take:-0}
    [ "$take" -lt $((nsim * 4)) ] && take=$((nsim * 4)); [ "$take" -gt 400 ] && take=400
    [ $((c + take)) -gt "$total" ] && take=$((total - c))
    sed -n "$((c + 1)),$((c + take))p" "$rank" > "$P/slice_${teacher}_${key}.txt"
    echo "[$teacher/$key] pass $pass: ランク $((c + 1))〜$((c + take)) を $nsim 本で(成功率見込み $rate)  $(date '+%H:%M')"
    local i pids=()
    for i in $(seq 0 $((nsim - 1))); do
      awk -v n="$nsim" -v i="$i" 'NR % n == i' "$P/slice_${teacher}_${key}.txt" > "$P/shard_${teacher}_${key}_$i.txt"
      [ -s "$P/shard_${teacher}_${key}_$i.txt" ] || continue
      collect_one "$teacher" "$((port + i))" "$P/shard_${teacher}_${key}_$i.txt" "$pool" "${teacher}_${key}_$i" \
        "$P/logs/collect_${teacher}_${key}_$i.log" &
      pids+=($!)
    done
    [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}" 2>/dev/null
    c=$((c + take)); echo "$c" > "$cur"
    read -r have eps files < <("$PY" "$KIT/oft_gpu/rp_tally.py" --pool "$pool" --cat "$cat" --brief)
    echo "[$teacher/$key] pass $pass 後: 成功 $have / eps $eps / files $files  $(date '+%H:%M')"
    grep -h "秒/本" "$P/logs/collect_${teacher}_${key}_"*.log 2>/dev/null | tail -1 | sed 's/^/  /'
    grep -lh "Traceback" "$P/logs/collect_${teacher}_${key}_"*.log 2>/dev/null | head -2 | sed 's/^/  ★ Traceback: /'
  done
  if [ "$have" -ge "$target" ]; then echo "目標達成 $have/$target (eps $eps, ランク $c/$total)" > "$done"
  else echo "ランク表を使い切り $have/$target (eps $eps)" > "$done"; fi
  echo "[$teacher/$key] $(cat "$done")"; stamp "r08_${teacher}_${key}"
}
lane_oft() { run_job oft "Objects Layout"    objects "$RP_TGT_OFT_OBJECTS" "$OFT_PORT" "$RP_NSIM_OFT"
             run_job oft "Camera Viewpoints" camera  "$RP_TGT_OFT_CAMERA"  "$OFT_PORT" "$RP_NSIM_OFT"
             run_job oft "Sensor Noise"      noise   "$RP_TGT_OFT_NOISE"   "$OFT_PORT" "$RP_NSIM_OFT"; }
lane_pi()  { run_job pi  "Objects Layout"    objects "$RP_TGT_PI_OBJECTS"  "$PI_PORT"  "$RP_NSIM_PI"
             run_job pi  "Sensor Noise"      noise   "$RP_TGT_PI_NOISE"    "$PI_PORT"  "$RP_NSIM_PI"; }
say "r08 収集 (OFT レーン $RP_NSIM_OFT 本 + π レーン $RP_NSIM_PI 本 / nproc $NPROC)"
eta "3〜6 時間。必要エピソード ≈ (750+750)/0.5 + 700/0.55 + (400+400)/0.5 ≈ 5,900 本。1 本 ≈ 250 步"
guard_disk 30
lane_oft > "$P/logs/lane_oft.log" 2>&1 & L1=$!
lane_pi  > "$P/logs/lane_pi.log"  2>&1 & L2=$!
# 進捗を 10 分ごとに要約(両レーンのログ末尾)。tee 先の chain.log で追える
while kill -0 $L1 2>/dev/null || kill -0 $L2 2>/dev/null; do
  sleep 600
  echo "--- $(date '+%H:%M') 経過 $(( ($(date +%s) - CHAIN_T0) / 60 )) 分 / 空き $(free_gb)GB ---"
  tail -1 "$P/logs/lane_oft.log" | sed 's/^/  oft: /'; tail -1 "$P/logs/lane_pi.log" | sed 's/^/  pi : /'
done
wait $L1; rc1=$?; wait $L2; rc2=$?
echo "レーン終了: oft rc=$rc1 / pi rc=$rc2"
tail -4 "$P/logs/lane_oft.log"; tail -3 "$P/logs/lane_pi.log"
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] || echo "★ 失敗したレーンがある。ログ: $P/logs/lane_*.log(再実行で続きから)"

# ===== r09: 集計 =====
say "r09 集計"
"$PY" "$KIT/oft_gpu/rp_tally.py" $(for d in "$POOLS"/pool_rp_*; do echo "--pool $d"; done) \
  --md "$RES/rp_summary.md" --json "$RES/rp_summary.json" || true
for d in "$POOLS"/pool_rp_*; do
  [ -d "$d" ] && echo "  $(basename "$d"): $(ls "$d"/*.npz 2>/dev/null | wc -l) npz / $(du -sh "$d" | cut -f1)"
done

# ===== r10: HF へ退避(data/pool_rp_<teacher>_<cat>.tar.zst を 2GB 分割) =====
say "r10 HF へ退避 ($HF_PAYLOAD data/)"; eta "15〜30 分(20GB 級)"
for d in "$POOLS"/pool_rp_*; do
  [ -d "$d" ] || continue
  name=$(basename "$d"); n=$(ls "$d"/*.npz 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || { echo "  $name: npz 無し → 退避しない"; continue; }
  if need "r10_$name" "$P/up_$name.ok"; then
    guard_disk 25
    rm -f "$STG/$name".tar.zst.part_* "$STG/$name.sha256"
    echo "  $name: tar($n npz) → 2GB 分割"
    tar --zstd -cf - -C "$POOLS" "$name" | split -b 2000m -d - "$STG/$name.tar.zst.part_" || { echo "★ tar 失敗 $name"; continue; }
    (cd "$STG" && sha256sum "$name".tar.zst.part_* > "$name.sha256")
    if "$PYPI" - "$STG" "$name" <<'EOF'
import sys, os, glob
from huggingface_hub import HfApi
stg, name = sys.argv[1], sys.argv[2]
repo = os.environ["HF_PAYLOAD"]; api = HfApi()
files = sorted(glob.glob(os.path.join(stg, name + ".tar.zst.part_*"))) + [os.path.join(stg, name + ".sha256")]
for f in files:
    dst = "data/" + os.path.basename(f)
    print("   upload", dst, f"{os.path.getsize(f)/1e9:.2f}GB", flush=True)
    api.upload_file(path_or_fileobj=f, path_in_repo=dst, repo_id=repo, repo_type="dataset")
have = set(api.list_repo_files(repo, repo_type="dataset"))
miss = [os.path.basename(f) for f in files if "data/" + os.path.basename(f) not in have]
if miss:
    raise SystemExit("★ アップロード後に見えない: " + ", ".join(miss))
print("   OK:", len(files), "files")
EOF
    then touch "$P/up_$name.ok"; stamp "r10_$name"; rm -f "$STG/$name".tar.zst.part_*
    else echo "★ $name の退避失敗(再実行で再試行)"; fi
  else echo "  $name: 退避済み"; fi
done
"$PYPI" - "$RES/rp_summary.md" <<'EOF' || true
import sys, os
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj=sys.argv[1], path_in_repo="results/rp_summary.md",
                    repo_id=os.environ["HF_PAYLOAD"], repo_type="dataset")
print("  results/rp_summary.md を上げた")
EOF

# ===== r11: 終了 =====
say "r11 サーバ停止"
stop_servers
cat "$RES/rp_summary.md" 2>/dev/null || true
echo "復元(Mac / 箱): cat pool_rp_X.tar.zst.part_* | tar --zstd -x   (sha256 は pool_rp_X.sha256)"
echo "★ ここで Pod を停止/削除する(課金停止)。RUNPOD.md「終了」。/workspace を残すなら stop(ボリューム課金 X ドル/GB/月)、残さないなら terminate"
