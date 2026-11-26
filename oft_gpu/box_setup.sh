#!/bin/bash
# 配布GPU環境(RTX PRO 6000 Blackwell / Jupyter)に学習+評価の venv を作る。
# box_chain.sh の s03 から呼ばれる。単体でも再実行可(冪等)。
#
# 既知の罠(実測由来):
#   - transformers は fork 必須 → vendor 同梱を使う(pip で transformers を入れない)
#   - torch は cu130。cu12x だと Blackwell(sm_120) で動かない
#   - 描画は EGL vendor 設定が無いと 274 倍遅い → 最後に必ず描画ベンチで検証
#   - huggingface_hub==0.23.0 の pin は fork 4.40.1 の前提。絶対に上げない
set -uo pipefail
ROOT=${ROOT:-/work}
KIT=$ROOT/kit
LP=$ROOT/LIBERO-plus
FIN=$ROOT/finrepo
VENV=${VENV:-$HOME/venv_parc}   # ${HOME}側=自動永続。次セッションで再構築不要
PY=$VENV/bin/python
P=$HOME/data/parc; mkdir -p "$P"

echo "=== [setup] venv ==="
if [ ! -x "$PY" ]; then
  (command -v python3.10 >/dev/null && python3.10 -m venv "$VENV") || python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
fi
"$PY" -c "import sys; print('python', sys.version)"

echo "=== [setup] torch (cu130) ==="
if ! "$PY" -c "import torch" 2>/dev/null; then
  "$VENV/bin/pip" install -q torch==2.11.0 torchvision \
      --index-url https://download.pytorch.org/whl/cu130 \
    || "$VENV/bin/pip" install -q torch==2.11.0 torchvision
fi
"$PY" - <<'EOF'
import torch
ok = torch.cuda.is_available()
print("torch", torch.__version__, "| cuda", ok,
      "|", torch.cuda.get_device_name(0) if ok else "GPU無し")
assert ok, "★ CUDA が見えない。torch の CUDA 版/ドライバを確認"
EOF

echo "=== [setup] 学習系の依存 ==="
# 提出物の requirements(torch pin 無し版)を使い、transformers は vendor で供給する
grep -viE "^(torch|transformers)" "$KIT/oft/requirements.no-torch-pin.txt" > /tmp/req_oft.txt || true
"$VENV/bin/pip" install -q -r /tmp/req_oft.txt
# ★ peft は新版だと transformers 5.x + tokenizers 0.23 を引き込み、fork 4.40.1 が
#   起動不能になる(dependency_versions_check)。openvla-oft と同世代の 0.11.1 に固定。
"$VENV/bin/pip" install -q peft==0.11.1 safetensors "timm==0.9.16" einops fastapi uvicorn requests

echo "=== [setup] fork transformers 検証 (罠#1) ==="
N=$(grep -c "Moo Jin" "$KIT/finals_sub/vendor/transformers/models/llama/modeling_llama.py" || true)
echo "vendor transformers の 'Moo Jin' 出現: $N"
[ "${N:-0}" -ge 1 ] || { echo "★ 中断: vendor が fork ではない"; exit 1; }

[ -d "$LP/libero/libero" ] || { echo "★ 中断: $LP が無い。chain の s01_lp が走っていない"; exit 1; }
echo "=== [setup] シミュレータ (評価用) ==="
# ★ 採点環境の正確なピン(公式 finrepo/setup.sh と README「採点環境」から転記)。
#   mujoco 3.12 は robosuite 1.4.0 の get_joint_qpos_addr assert で死ぬ(実測)。
#   numpy 2.x も LIBERO/robosuite が想定外(公式setupが 1.26.4 を強制)。
"$VENV/bin/pip" install -q mujoco==3.7.0 robosuite==1.4.0 termcolor numpy==1.26.4 "gym==0.25.2" \
  bddl==3.6.0 scikit-image==0.25.2 scipy==1.15.3 opencv-python-headless==4.11.0.86 \
  matplotlib==3.10.9 easydict==1.13 "imageio[ffmpeg]" thop future hydra-core wandb \
  usd-core cloudpickle || { echo "★ sim依存のインストール失敗"; exit 1; }
if [ -d "$LP" ] && ! "$PY" -c "import libero" 2>/dev/null; then
  "$VENV/bin/pip" install -q -e "$LP" 2>/dev/null || echo "(libero editable install 失敗 → PYTHONPATH で使う)"
fi

echo "=== [setup] LIBERO アセット解決 ==="
ASSETS="$LP/libero/libero/assets"
if [ -d "$ASSETS" ] && [ "$(du -sm "$ASSETS" 2>/dev/null | cut -f1)" -gt 1000 ]; then
  echo "アセットあり: $(du -sh "$ASSETS" | cut -f1)"
else
  # ① 配布データセット(読み取り専用)から探す ② payload の assets tar をDL→展開→即削除
  CAND=$(find "$HOME/dataset" -maxdepth 5 -type d -name assets 2>/dev/null | grep -i libero | head -1)
  if [ -n "$CAND" ]; then
    echo "~/dataset のアセットへ symlink: $CAND"
    rm -rf "$ASSETS"; ln -s "$CAND" "$ASSETS"
  else
    echo "assets tar をDL(8GB)→展開→削除(tarエラーは $P/untar_assets.log へ)"
    F=$(python3 - <<PYEOF
from huggingface_hub import hf_hub_download
print(hf_hub_download("${HF_PAYLOAD:?}", "assets/libero_assets.tar.zst",
                      repo_type="dataset", local_dir="$ROOT/payload"))
PYEOF
) || { echo "★ assets tar のDL失敗"; exit 1; }
    rm -rf "$ASSETS"
    if ! tar --zstd --no-same-owner -xf "$F" -C "$LP/libero/libero/" 2>> "$P/untar_assets.log"; then
      echo "★ アセット展開失敗。tarエラー末尾と df:"
      tail -3 "$P/untar_assets.log"; df -h / | tail -1
      rm -f "$F"    # 8GBのtarを残さない
      exit 1
    fi
    rm -f "$F"
  fi
fi

echo "=== [setup] fork前提ピンの復元(後から入った依存が上書きするため最後に実施) ==="
"$VENV/bin/pip" uninstall -q -y transformers 2>/dev/null || true
"$VENV/bin/pip" install -q tokenizers==0.19.1 huggingface_hub==0.23.0 "timm==0.9.16"
"$PY" - <<'PYEOF'
import tokenizers, huggingface_hub, timm, numpy, mujoco, robosuite
assert tokenizers.__version__.startswith("0.19"), tokenizers.__version__
assert numpy.__version__ == "1.26.4", "numpy: " + numpy.__version__
assert mujoco.__version__ == "3.7.0", "mujoco: " + mujoco.__version__
assert robosuite.__version__.startswith("1.4"), "robosuite: " + robosuite.__version__
assert huggingface_hub.__version__ == "0.23.0", huggingface_hub.__version__
assert timm.__version__.startswith("0.9."), "timm: " + timm.__version__
try:
    import transformers
    raise SystemExit("★ PyPI transformers が残っている: " + transformers.__version__)
except ImportError:
    pass
print("ピン復元 OK: tokenizers", tokenizers.__version__, "/ hub 0.23.0 / timm", timm.__version__,
      "/ numpy", numpy.__version__, "/ mujoco", mujoco.__version__, "/ PyPI transformers 無し")
PYEOF

echo "=== [setup] LIBERO 設定(初回importの対話プロンプト封じ) ==="
mkdir -p "$HOME/.libero"
cat > "$HOME/.libero/config.yaml" <<CFGEOF
assets: $LP/libero/libero/assets
bddl_files: $LP/libero/libero/bddl_files
benchmark_root: $LP/libero/libero
datasets: $LP/datasets
init_states: $LP/libero/libero/init_files
CFGEOF

echo "=== [setup] EGL (罠: vendor 設定が無いと 274 倍遅い) ==="
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
if [ ! -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
  sudo mkdir -p /usr/share/glvnd/egl_vendor.d 2>/dev/null && \
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
    | sudo tee /usr/share/glvnd/egl_vendor.d/10_nvidia.json >/dev/null 2>&1 \
    || echo "(EGL vendor json を書けない。__EGL_VENDOR_LIBRARY_FILENAMES で代替する)"
fi
export __EGL_VENDOR_LIBRARY_FILENAMES=${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}

echo "=== [setup] 描画ベンチ (>100ms/frame なら EGL が壊れている) ==="
echo "=== [setup] LIBERO import 検証(欠落を一括検出) ==="
export MPLBACKEND=Agg   # Jupyterのinlineバックエンド継承でmatplotlibが死ぬのを防ぐ
PYTHONPATH="$LP:$KIT" "$PY" - <<'IMPEOF'
import importlib
missing = []
for m in ["skimage", "scipy", "cv2", "matplotlib", "robosuite", "bddl", "easydict", "mujoco"]:
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append(f"{m}: {type(e).__name__} {e}")
if missing:
    print("★ 欠落/不良モジュール:")
    [print("  " + x) for x in missing]
    raise SystemExit(1)
import libero.libero.benchmark  # noqa
from libero.libero.envs import OffScreenRenderEnv  # noqa
print("LIBERO import OK")
IMPEOF
[ $? -eq 0 ] || { echo "★ LIBERO import 検証失敗"; exit 1; }
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
PYTHONPATH="$LP:$KIT" "$PY" - <<'EOF'
import os, time
os.environ.setdefault("MUJOCO_GL", "egl")
from libero.libero import benchmark  # noqa: F401
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path
import glob
b = sorted(glob.glob(get_libero_path("bddl_files") + "/libero_object/*.bddl"))[0]
env = OffScreenRenderEnv(bddl_file_name=b, camera_heights=128, camera_widths=128)
env.reset()
import numpy as np
# ★ 初回はコンテキスト生成+シェーダコンパイルで200ms級になる(実測206.8ms)。
#   ウォームアップ5歩を計測から除く。実力値はRTX PRO 6000で9.2ms/step。
for _ in range(5):
    env.step(np.zeros(env.robots[0].action_dim))
t0 = time.time()
for _ in range(20):
    env.step(np.zeros(env.robots[0].action_dim))
dt = (time.time() - t0) / 20 * 1000
print(f"描画+step: {dt:.1f} ms/step")
assert dt < 100, f"★ 遅すぎる({dt:.0f}ms)。EGL vendor 設定を確認"
env.close()
EOF
[ $? -eq 0 ] || { echo "★ 描画ベンチ失敗。評価が全滅するのでここで止める"; exit 1; }
echo "=== [setup] 完了 ==="
