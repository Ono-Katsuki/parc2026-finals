#!/bin/bash
# Runpod の余りで T3 の自己ロールアウト(chain7 の π₀.₅、公式4タスク、jitter)を集める。
# 前提: runpod_collect.sh の r01〜r07 済み(venv_pi、pi_base、kit、LIBERO-plus)、finrepo 展開済み、
#       /workspace/parc/chain7_partial.pt(Mac から scp)と /workspace/parc/chain7_partial.done。
# 手順: π レーン(r08_pi_noise の stamp)の完了を待つ → 基準の π サーバ 3 台を止めて VRAM を空ける →
#       partial.pt から checkpoint を組む → chain7 サーバ 3 台(:8400〜) → 収集器 3 本(init を 3 分割、1 サーバ 1 クライアント)
#       → soup は成功配置(2,8,10,20,23)だけ → tar → HF data/pool_t3_self_rp.tar.zst
set -uo pipefail
ROOT=/workspace/parc; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; FIN=$ROOT/finrepo
P=$ROOT/state; ST=$P/stamps; PYPI=/workspace/venv_pi/bin/python; PY=/workspace/venv_parc/bin/python
HFC=$KIT/finals_pi/model_weights/hf_cache; OUT=$ROOT/pools/pool_t3_self_rp; SFT=$ROOT/sft_t3_official7
say() { echo -e "\n########## $(date '+%m/%d %H:%M') $* ##########"; }
export HF_PAYLOAD=${HF_PAYLOAD:-katsukiono/parc2026-box}
mkdir -p "$P/logs" "$OUT"

say "t0 待ち: chain7 重み転送と π レーン完了"
until [ -f "$ROOT/chain7_partial.done" ]; do sleep 60; done
until [ -f "$ST/r08_pi_noise" ]; do sleep 120; done   # π レーンの最後のジョブ(Sensor)の stamp
echo "π レーン完了を確認 $(date '+%H:%M')"

say "t1 基準 π サーバを止めて VRAM を空ける"
for f in "$P"/srv_pi_*.pid; do [ -s "$f" ] && kill "$(cat "$f")" 2>/dev/null; done
pkill -f "srv_pi_[0-9]*/policy_server.py" 2>/dev/null; sleep 10
nvidia-smi --query-gpu=memory.used --format=csv,noheader

say "t2 checkpoint 再構築 (partial.pt + pi_base)"
if [ ! -s "$SFT/checkpoint/model.safetensors" ]; then
  mkdir -p "$SFT"; ln -sf "$ROOT/chain7_partial.pt" "$SFT/trained_params.partial.pt"; echo 8000 > "$SFT/partial_step.txt"  # rebuild_ckpt が step 表示に読む
  (cd "$KIT" && HF_HOME=$HFC HF_HUB_CACHE=$HFC "$PYPI" work/rebuild_ckpt.py "$SFT" "$ROOT/pi_base/policy") || { echo "★ rebuild 失敗"; exit 1; }
  for f in policy_preprocessor.json policy_postprocessor.json policy_preprocessor_step_2_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
    [ -e "$SFT/checkpoint/$f" ] || cp "$ROOT/pi_base/policy/$f" "$SFT/checkpoint/$f"; done
fi
sha256sum "$SFT/checkpoint/model.safetensors" | cut -c1-16

say "t3 chain7 サーバ 3 台 (:8400〜8402)"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for i in 0 1 2; do
  srv=$ROOT/srv_t3_$i; rm -rf "$srv"; mkdir -p "$srv/model_weights"
  cp "$KIT/finals_pi/policy_server.py" "$srv/"; ln -s "$KIT/finals_pi/vendor" "$srv/vendor"
  ln -s "$SFT/checkpoint" "$srv/model_weights/policy"; ln -s "$HFC" "$srv/model_weights/hf_cache"
  PARC_IMGFIX=1 HF_HOME=$HFC HF_HUB_CACHE=$HFC setsid "$PYPI" "$srv/policy_server.py" --port $((8400 + i)) --host 127.0.0.1 > "$P/logs/srv_t3_$i.log" 2>&1 < /dev/null &
  echo $! > "$P/srv_t3_$i.pid"
done
for i in 0 1 2; do
  for n in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((8400 + i))/health" && break; sleep 5; done
  grep -q "without loading pretrained weights\|Could not load state dict" "$P/logs/srv_t3_$i.log" && { echo "★ サーバ #$i が重みを読めていない"; exit 1; }
  curl -s -o /dev/null "http://127.0.0.1:$((8400 + i))/health" || { echo "★ サーバ #$i 起動失敗"; tail -5 "$P/logs/srv_t3_$i.log"; exit 1; }
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader

say "t4 収集 (3 タスク × 25 init × 12 ep、init を 3 分割 + soup 成功配置)"
export PYTHONPATH="$LP:$KIT:$FIN" PARC_LIBERO="$LP" PARC_FIN="$FIN"
C="$PY $KIT/work/collect_self_t3.py --bddl-dir $FIN/compe/t3/assets/bddl_files/libero_t3 --init-dir $FIN/compe/t3/assets/init_files/libero_t3"
pids=()
$C --server-url http://127.0.0.1:8400 --tasks red_mug,two_mugs,yellow_book --start-init 0  --inits 9 --eps-per-init 12 --jitter 0.03 --seed 11 --out "$OUT/s0" --resume > "$P/logs/t3self_0.log" 2>&1 & pids+=($!)
$C --server-url http://127.0.0.1:8401 --tasks red_mug,two_mugs,yellow_book --start-init 9  --inits 8 --eps-per-init 12 --jitter 0.03 --seed 12 --out "$OUT/s1" --resume > "$P/logs/t3self_1.log" 2>&1 & pids+=($!)
$C --server-url http://127.0.0.1:8402 --tasks red_mug,two_mugs,yellow_book --start-init 17 --inits 8 --eps-per-init 12 --jitter 0.03 --seed 13 --out "$OUT/s2" --resume > "$P/logs/t3self_2.log" 2>&1 & pids+=($!)
wait "${pids[@]}"
# soup: 成功配置に絞る(2 / 8-10 / 20 / 23)、jitter 小さめ
$C --server-url http://127.0.0.1:8400 --tasks alphabet_soup --start-init 2  --inits 1 --eps-per-init 24 --jitter 0.02 --seed 21 --out "$OUT/soup0" --resume > "$P/logs/t3self_soup0.log" 2>&1 &
$C --server-url http://127.0.0.1:8401 --tasks alphabet_soup --start-init 8  --inits 3 --eps-per-init 12 --jitter 0.02 --seed 22 --out "$OUT/soup1" --resume > "$P/logs/t3self_soup1.log" 2>&1 &
$C --server-url http://127.0.0.1:8402 --tasks alphabet_soup --start-init 20 --inits 4 --eps-per-init 12 --jitter 0.02 --seed 23 --out "$OUT/soup2" --resume > "$P/logs/t3self_soup2.log" 2>&1 &
# ★ 裸の wait はサーバ(setsid でも子)も待って永久に止まる(9/5 実測、1 時間ロス)。収集器の pid だけ待つ
while pgrep -f "collect_self_t3.py" >/dev/null; do sleep 20; done
for f in "$P"/logs/t3self_*.log; do echo "== $(basename $f)"; grep -h '"task"' "$f" | cut -c1-160; done

say "t5 退避 (HF data/pool_t3_self_rp.tar.zst)"
for f in "$P"/srv_t3_*.pid; do [ -s "$f" ] && kill "$(cat "$f")" 2>/dev/null; done
(cd "$ROOT/pools" && tar --zstd -cf "$ROOT/stage_pool_t3_self_rp.tar.zst" pool_t3_self_rp) && ls -la "$ROOT/stage_pool_t3_self_rp.tar.zst"
/workspace/venv_boot/bin/python - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi(); p = "/workspace/parc/stage_pool_t3_self_rp.tar.zst"
api.upload_file(path_or_fileobj=p, path_in_repo="data/pool_t3_self_rp.tar.zst", repo_id=os.environ["HF_PAYLOAD"], repo_type="dataset")
print("OK: uploaded data/pool_t3_self_rp.tar.zst", os.path.getsize(p))
EOF
say "T3 自己ロールアウト完了"
