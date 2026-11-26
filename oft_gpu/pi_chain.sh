#!/bin/bash
# 配布GPU環境で π₀.₅ の T3 SFT(公式init起点の手続きデータ)→公式4タスク評価→holdout を回すチェーン。
# Mac の work/chain_pi_t3_official.sh と同じ手順を、box の CUDA + fast trainer で。
#
# 前提: box_chain.sh の s01(kit/LIBERO/finrepo/assets) と s03(venv_parc=LIBERO側 venv) が済んでいること。
#       π 側は別 venv(venv_pi: transformers 5.5.4)を本スクリプトが作る。Mac と同じ「venv 分離」構成。
# Jupyter のセルから:
#   !HF_PAYLOAD=<hfユーザ>/parc2026-box bash /work/kit/oft_gpu/pi_chain.sh 2>&1 | tee -a ~/data/parc/pi_chain.log
# ノブ: TAG(既定 official5) POOLS(束ねる採取プール) STEPS(既定 4000) KNOISE(既定 8) BATCH(既定 8→ベンチで自動半減)
#       T3_OFFICIAL_EPS(既定 25)
set -uo pipefail

export ROOT=${ROOT:-/work}
export HF_PAYLOAD=${HF_PAYLOAD:?例: export HF_PAYLOAD=<hfユーザ>/parc2026-box}
PI_BASE_REPO=${PI_BASE_REPO:-lerobot/pi05_libero_finetuned_v044}   # 手元の「素」と同一物(ハッシュ確認済み)
KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; FIN=$ROOT/finrepo
VENV=${VENV:-$HOME/venv_parc}; PY=$VENV/bin/python                 # LIBERO 側(sim・評価)
VPI=${VPI:-$HOME/venv_pi}; PYPI=$VPI/bin/python                     # π 側(学習・policy_server)
DATA=$HOME/parc_data
P=$HOME/data/parc; ST=$P/stamps; RES=$P/results
TAG=${TAG:-official5}
POOLS=${POOLS:-"pool_t3_official pool_t3_official_j03 pool_t3_official_j03b pool_t3_official_v1a pool_t3_official_v1b"}
STEPS=${STEPS:-4000}; KNOISE=${KNOISE:-8}; BATCH=${BATCH:-8}; LR=${LR:-2.5e-5}
RUN=$ROOT/pi_runs/$TAG
mkdir -p "$P" "$ST" "$RES" "$DATA" "$RUN"
export HF_HOME=$ROOT/hf HF_HUB_CACHE=$ROOT/hf MPLBACKEND=Agg
CHAIN_T0=$(date +%s)

say() { echo -e "\n########## $(date '+%m/%d %H:%M') $* ##########"; }
stamp() { touch "$ST/$1"; }
need() { [ -f "$ST/$1" ] && [ -e "$2" ] && return 1 || return 0; }
persist() { command -v parc-home-sync >/dev/null && parc-home-sync data-push || true; }
free_mb() { df -Pm "$1" 2>/dev/null | tail -1 | awk '{print $4}'; }
guard_disk() { local f; f=$(free_mb "$ROOT"); [ "$f" -ge 20000 ] || { echo "★ $ROOT の空き ${f}MB < 20GB。checkpoint(7.5GB)+途中保存が入らない"; exit 1; }; }
envsim() { export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"; }  # box_chain と同一
wait_http() { local i; for i in $(seq 1 "${3:-240}"); do
  curl -s -o /dev/null "$1" && return 0
  grep -q Traceback "$2" 2>/dev/null && { echo "★ サーバ起動失敗"; tail -15 "$2"; return 1; }
  sleep 5; done; echo "★ サーバ待ちタイムアウト"; tail -15 "$2"; return 1; }
fetch() {  # box_chain と同じ経路(payload に落として抽出後に削除)
  local rel=$1 dst=$2 f
  f=$("$PY" - "$rel" <<EOF
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("$HF_PAYLOAD", sys.argv[1], repo_type="dataset", local_dir="$ROOT/payload"))
EOF
) || return 1
  mkdir -p "$dst"; tar --zstd -xf "$f" -C "$dst" || return 1; rm -f "$f"; }

# ===== p00: 前提確認 =====
[ -f "$ST/s01_fin" ] && [ -d "$KIT/finals_pi" ] && [ -x "$PY" ] || {
  echo "★ 前提不足: box_chain.sh の s01/s03 が未了か、kit に finals_pi が無い(pack_payload.sh pi で上げ直す)"; exit 1; }
[ -f "$KIT/work/train_sft_pi05_fast.py" ] || { echo "★ kit に work/train_sft_pi05_fast.py が無い"; exit 1; }
[ -d "$KIT/work/repack/vendor/lerobot" ] || { echo "★ kit に work/repack/vendor(lerobot) が無い"; exit 1; }

# ===== p01: π 側 venv =====
if need p01 "$VPI/pi_ok"; then
  say "p01 venv_pi(transformers 5.5.4 系。LIBERO 側とは分離)"
  [ -x "$PYPI" ] || { (command -v python3.10 >/dev/null && python3.10 -m venv "$VPI") || python3 -m venv "$VPI"; }
  "$VPI/bin/pip" install -q --upgrade pip
  "$VPI/bin/pip" install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 \
    || "$VPI/bin/pip" install -q torch==2.11.0 torchvision==0.26.0
  grep -viE "^(torch|torchvision)" "$KIT/finals_pi/requirements.txt" > /tmp/req_pi.txt
  "$VPI/bin/pip" install -q -r /tmp/req_pi.txt || exit 1
  "$PYPI" - <<'EOF' || exit 1
import torch, transformers, safetensors
assert torch.cuda.is_available(), "★ CUDA が見えない"
assert transformers.__version__ == "5.5.4", transformers.__version__
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), "| transformers", transformers.__version__)
EOF
  touch "$VPI/pi_ok"; stamp p01
fi

# ===== p02: ベース重み(公開 v044) =====
if need p02 "$ROOT/pi_base/policy/config.json"; then
  say "p02 π₀.₅ ベース取得 ($PI_BASE_REPO, 7GB)"
  "$PYPI" - <<EOF || exit 1
from huggingface_hub import snapshot_download
snapshot_download("$PI_BASE_REPO", local_dir="$ROOT/pi_base/policy")
EOF
  "$PYPI" - <<EOF || exit 1
import hashlib, pathlib
p = pathlib.Path("$ROOT/pi_base/policy/model.safetensors")
h = hashlib.sha256(); f = p.open("rb")
h.update(f.read(200*2**20)); f.seek(-100*2**20, 2); h.update(f.read())
print("base 先頭200MB+末尾100MB sha256:", h.hexdigest()[:16], p.stat().st_size)
EOF
  stamp p02
fi
guard_disk

# ===== p03: 採取プール =====
if need p03 "$DATA/pool_t3_official_j03b"; then
  say "p03 公式init起点プール取得 (pool_t3_official_all.tar.zst 3.0GB)"
  fetch data/pool_t3_official_all.tar.zst "$DATA" || exit 1
  stamp p03
fi
for d in $POOLS; do [ -d "$DATA/$d" ] || { echo "★ $DATA/$d が無い(POOLS を見直す)"; exit 1; }; done

# ===== p10: 束ね → 平坦化 → ラベル → 分布ゲート(Mac chain と同一) =====
if need "p10_$TAG" "$RUN/labels.csv"; then
  say "p10 前処理 [$TAG]"
  rm -rf "$RUN/rev" "$RUN/flat"; mkdir -p "$RUN/rev"
  # ★ 初回82本と j03 の red mug は指幅0.008の掬い上げ把持(欠陥)なので除外(Mac の queue_chain4 と同じ)
  for d in $POOLS; do
    for f in "$DATA/$d"/*.npz; do
      case "$d" in pool_t3_official|pool_t3_official_j03) case "$f" in *red_mug*) continue;; esac;; esac
      ln -f "$f" "$RUN/rev/${d#pool_t3_official}__$(basename "$f")" 2>/dev/null || cp "$f" "$RUN/rev/${d#pool_t3_official}__$(basename "$f")"
    done
  done
  echo "束ね: $(ls "$RUN/rev" | wc -l) ファイル"
  "$PYPI" "$KIT/oft_gpu/rev_to_dpo.py" --src "$RUN" --out "$RUN/flat" \
    --exclude "$KIT/work/evalcfg/t3_holdout_stems.txt" || exit 1
  "$PYPI" - "$RUN" <<'PY' || exit 1
import numpy as np, json, csv, glob, pathlib, sys
run = sys.argv[1]; rows = []
for f in sorted(glob.glob(f"{run}/flat/*.npz")):
    p = pathlib.Path(f); m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    rows.append({"task_id": m.get("task_id", p.stem), "file": p.name, "suite": m.get("suite", "libero_t3"),
                 "category": m.get("category", "Track3"), "category_official": m.get("category", "Track3"),
                 "difficulty_level": "3", "n_ep": len(m.get("episodes", [])),
                 "n_success": sum(1 for e in m.get("episodes", []) if e.get("success"))})
assert rows, "★ 平坦化後が空"
with open(f"{run}/labels.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"ラベル {len(rows)} 行 / 成功 {sum(r['n_success'] for r in rows)} 本")
SIG = np.array([0.336, 0.378, 0.445, 0.039, 0.063, 0.078, 0.999])
A = np.concatenate([np.asarray(np.load(f, allow_pickle=True)[k], np.float64)
                    for f in glob.glob(f"{run}/flat/*.npz")
                    for k in np.load(f, allow_pickle=True).files if k.startswith("action_")])
Z = np.abs(A[:, :6] / SIG[:6]); bad = 100 * (Z > 5).mean()
for i, nm in enumerate(["x", "y", "z", "roll", "pitch", "yaw"]):
    print(f"  {nm:6} |z|中央 {np.median(Z[:,i]):5.2f} 最大 {Z[:,i].max():6.2f} %>5 {100*(Z[:,i]>5).mean():.2f}")
print(f"★ゲート |z|>5 = {bad:.3f}%  (frames {len(A):,})  上限 0.5%"); sys.exit(0 if bad < 0.5 else 1)
PY
  [ -s "$RUN/labels.csv" ] && stamp "p10_$TAG" || { echo "★ 分布ゲート FAIL。学習に進まない"; exit 1; }
fi

# ===== p15: 20step ベンチでバッチを決める(OOM なら半減) =====
TRAIN_COMMON=(--policy "$ROOT/pi_base/policy" --data "$RUN/flat" --labels "$RUN/labels.csv"
  --holdout 0 --holdout-file "$KIT/work/evalcfg/t3_holdout_stems.txt"
  --boundary-stride 1 --surface expert --lr "$LR" --device cuda --k-noise "$KNOISE")
# ★ トークナイザ(google/paligemma-3b-pt-224)は kit 同梱の hf_cache から。trainer は HF_HUB_OFFLINE=1 を立てるので
#   HF_HOME をここへ向けないと「couldn't connect to huggingface.co」で落ちる(Mac ベンチ 9/4 実測)
PIHF=$KIT/finals_pi/model_weights/hf_cache
if need "p15_$TAG" "$RUN/bench.txt"; then
  say "p15 学習ベンチ [$TAG] (batch $BATCH から)"
  B=$BATCH
  while [ "$B" -ge 1 ]; do
    echo "--- batch=$B k=$KNOISE ---"
    if HF_HOME=$PIHF HF_HUB_CACHE=$PIHF "$PYPI" "$KIT/work/train_sft_pi05_fast.py" "${TRAIN_COMMON[@]}" \
         --batch "$B" --bench 20 --out "$RUN/bench" 2>&1 | tee /tmp/pi_bench_$B.log | grep -E "秒/step|本/秒|Error|OOM"; then
      if grep -q "ベンチ完了" /tmp/pi_bench_$B.log; then
        { echo "BATCH=$B"; grep -E "秒/step|本/秒" /tmp/pi_bench_$B.log; } > "$RUN/bench.txt"; break
      fi
    fi
    echo "(batch=$B は失敗 → 半分にする)"; B=$((B / 2))
  done
  [ -s "$RUN/bench.txt" ] || { echo "★ ベンチ全滅"; exit 1; }
  stamp "p15_$TAG"
fi
BATCH=$(grep "^BATCH=" "$RUN/bench.txt" | cut -d= -f2); cat "$RUN/bench.txt"

# ===== p20: 学習 =====
if need "p20_$TAG" "$RUN/sft/checkpoint/model.safetensors"; then
  say "p20 SFT [$TAG] steps=$STEPS batch=$BATCH k=$KNOISE (実効 $((BATCH * KNOISE)))"
  guard_disk
  HF_HOME=$PIHF HF_HUB_CACHE=$PIHF "$PYPI" "$KIT/work/train_sft_pi05_fast.py" "${TRAIN_COMMON[@]}" \
    --batch "$BATCH" --steps "$STEPS" --save-every 500 --save-full \
    --out "$RUN/sft" 2>&1 | grep -vE "WARNING" | tee "$P/pi_sft_$TAG.log" | grep -E "sft\]|保存|Error|Traceback|★"
  [ -s "$RUN/sft/checkpoint/model.safetensors" ] || { echo "★ checkpoint 無し(保存失敗?)"; tail -8 "$P/pi_sft_$TAG.log"; exit 1; }
  for f in policy_preprocessor.json policy_postprocessor.json \
           policy_preprocessor_step_2_normalizer_processor.safetensors \
           policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
    [ -e "$RUN/sft/checkpoint/$f" ] || cp "$ROOT/pi_base/policy/$f" "$RUN/sft/checkpoint/$f"
  done
  "$PYPI" - "$RUN/sft/checkpoint/model.safetensors" <<'PY'
import hashlib, sys, pathlib
p = pathlib.Path(sys.argv[1]); print("checkpoint sha256", hashlib.sha256(p.read_bytes()).hexdigest()[:16], p.stat().st_size)
PY
  # 学習面だけの partial.pt(2.8GB)を永続側へ。checkpoint は消えても rebuild_ckpt.py で組み直せる
  if [ -s "$RUN/sft/trained_params.pt" ]; then cp "$RUN/sft/trained_params.pt" "$RES/pi_${TAG}_trained_params.pt"
  else cp "$RUN/sft/trained_params.partial.pt" "$RES/pi_${TAG}_trained_params.partial.pt" 2>/dev/null || true; fi
  cp "$RUN/sft/metrics.jsonl" "$RES/pi_${TAG}_metrics.jsonl" 2>/dev/null || true
  stamp "p20_$TAG"; persist
fi

# ===== p60: 評価(公式4タスク×25ep init注入 + holdout 50×2)。サーバは π venv、sim は LIBERO venv =====
pi_t3_eval() {  # pi_t3_eval <checkpoint dir> <名前>
  local model=$1 name=$2 srv SRV
  srv=$ROOT/pisrv_$name
  if need "p60_$name" "$RES/pi_t3_${name}_official.json"; then
    say "p60 T3 評価: $name"
    rm -rf "$srv"; mkdir -p "$srv/model_weights"
    cp "$KIT/finals_pi/policy_server.py" "$srv/"; ln -s "$KIT/finals_pi/vendor" "$srv/vendor"
    ln -s "$model" "$srv/model_weights/policy"
    ln -s "$KIT/finals_pi/model_weights/hf_cache" "$srv/model_weights/hf_cache"
    # ★ PARC_IMGFIX=1 は Mac の chain と同じ(正面/手首の配線)。省くと T3 は 0 のまま
    PARC_IMGFIX=1 "$PYPI" "$srv/policy_server.py" --port 8300 > "$P/pisrv_$name.log" 2>&1 &
    SRV=$!
    wait_http http://127.0.0.1:8300/ "$P/pisrv_$name.log" 240 || { kill $SRV; return 1; }
    # ★ 高速ローダは *.safetensors を無言で読む。fallback の文言が出たら乱数モデルなので止める
    if grep -q "without loading pretrained weights\|Could not load state dict" "$P/pisrv_$name.log"; then
      echo "★ サーバが重みを読めていない(乱数モデル)。評価しない"; tail -8 "$P/pisrv_$name.log"; kill $SRV; return 1; fi
    envsim
    PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" \
      --bddl-dir "$FIN/compe/t3/assets/bddl_files/libero_t3" \
      --init-dir "$FIN/compe/t3/assets/init_files/libero_t3" \
      --server-url http://127.0.0.1:8300 --limit 0 --episodes "${T3_OFFICIAL_EPS:-25}" \
      --out "$RES/pi_t3_${name}_official.json" 2>&1 | tail -14
    PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" --bddl-dir "$KIT/work/t3_holdout" \
      --server-url http://127.0.0.1:8300 --limit 50 --episodes 2 \
      --out "$RES/pi_t3_${name}_holdout.json" 2>&1 | tail -6
    kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
    if [ -s "$RES/pi_t3_${name}_official.json" ]; then stamp "p60_$name"
    else echo "★ p60 $name: 結果jsonが無い。スタンプせず次回再実行"; tail -15 "$P/pisrv_$name.log"; fi
    persist
  fi
}
[ "${EVAL_BASE:-0}" = 1 ] && pi_t3_eval "$ROOT/pi_base/policy" base
pi_t3_eval "$RUN/sft/checkpoint" "$TAG"

say "p80 集計"
"$PY" - "$RES" <<'PY'
import json, glob, os, sys, statistics as st
for f in sorted(glob.glob(os.path.join(sys.argv[1], "pi_t3_*_official.json"))):
    d = json.load(open(f)); n = len(d)
    succ = sum(1 for e in d if e["done"] and not e["collided"]); grasp = sum(1 for e in d if e["obj_lift_max"] >= 0.03)
    print(f"{os.path.basename(f):40} 成功 {succ}/{n}  掴み {grasp}/{n}  衝突 {sum(e['collided'] for e in d)}  "
          f"step切れ {sum(1 for e in d if e['steps'] >= 300)}  目標距離中央 {st.median(e['obj_to_target'] for e in d):.3f}")
PY
echo "経過: $(( ($(date +%s) - CHAIN_T0) / 60 )) 分"
say "π チェーン完了。結果: ~/data/parc/results/pi_t3_${TAG}_*.json (data-push 済み)"
