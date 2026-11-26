#!/bin/bash
# 学習(runpod_train.sh の u20)中の余り GPU で T3 の自己ロールアウトを回し続ける副作業。
#   前提: rp_t3_self.sh を一度通していること(/workspace/parc/sft_t3_official7/checkpoint と finrepo がある)。
#   手順: u20 開始を待つ → chain7 サーバ 2 台(:8400/8401、VRAM 14GB) → まず 50 配置×jitter 0 の評価(提出判断用)
#         → seed と jitter を変えたラウンドを、学習が u40 に進むか /workspace/parc/state/t3side.stop が置かれるまで繰り返す
#         → tar → HF data/pool_t3_self_rp2.tar.zst → サーバ停止
#   1 サーバ 1 クライアント(policy_server は状態を持つ)。学習の秒/step が 20% 以上落ちたら NSRV=1 で立て直す。
set -uo pipefail
ROOT=/workspace/parc; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; FIN=$ROOT/finrepo
P=$ROOT/state; PYPI=/workspace/venv_pi/bin/python; PY=/workspace/venv_parc/bin/python
HFC=$KIT/finals_pi/model_weights/hf_cache; SFT=$ROOT/sft_t3_official7; OUT=$ROOT/pools/pool_t3_self_rp2
NSRV=${NSRV:-2}; STOP=$P/t3side.stop
say() { echo -e "\n########## $(date '+%m/%d %H:%M') $* ##########"; }
export HF_PAYLOAD=${HF_PAYLOAD:-katsukiono/parc2026-box}
mkdir -p "$P/logs" "$OUT"
[ -s "$SFT/checkpoint/model.safetensors" ] || { echo "★ chain7 checkpoint が無い(rp_t3_self.sh を先に)"; exit 1; }

say "s0 学習(u20)の開始を待つ"
until grep -q "u20 学習" "$P/train.log" 2>/dev/null; do [ -f "$STOP" ] && exit 0; sleep 120; done
echo "u20 を確認 $(date '+%H:%M')"

# ★ コンテナ層(apt で入れた libEGL.so.1 等)は Pod の stop/start で消える(9/6 実測)。毎回入れ直す
[ -e /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || apt-get install -y -qq libegl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1 > /dev/null 2>&1
say "s1 chain7 サーバ $NSRV 台 (:8400〜)"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for i in $(seq 0 $((NSRV - 1))); do
  curl -s -o /dev/null "http://127.0.0.1:$((8400 + i))/health" && continue
  srv=$ROOT/srv_t3_$i; rm -rf "$srv"; mkdir -p "$srv/model_weights"
  cp "$KIT/finals_pi/policy_server.py" "$srv/"; ln -s "$KIT/finals_pi/vendor" "$srv/vendor"
  ln -s "$SFT/checkpoint" "$srv/model_weights/policy"; ln -s "$HFC" "$srv/model_weights/hf_cache"
  PARC_IMGFIX=1 HF_HOME=$HFC HF_HUB_CACHE=$HFC setsid "$PYPI" "$srv/policy_server.py" --port $((8400 + i)) --host 127.0.0.1 > "$P/logs/srv_t3_$i.log" 2>&1 < /dev/null &
  echo $! > "$P/srv_t3_$i.pid"
done
for i in $(seq 0 $((NSRV - 1))); do
  for n in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((8400 + i))/health" && break; sleep 5; done
  grep -q "without loading pretrained weights\|Could not load state dict" "$P/logs/srv_t3_$i.log" && { echo "★ サーバ #$i が重みを読めていない"; exit 1; }
  curl -s -o /dev/null "http://127.0.0.1:$((8400 + i))/health" || { echo "★ サーバ #$i 起動失敗"; tail -5 "$P/logs/srv_t3_$i.log"; exit 1; }
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader

export PYTHONPATH="$LP:$KIT:$FIN" PARC_LIBERO="$LP" PARC_FIN="$FIN"
C="$PY $KIT/work/collect_self_t3.py --bddl-dir $FIN/compe/t3/assets/bddl_files/libero_t3 --init-dir $FIN/compe/t3/assets/init_files/libero_t3"
wait_collectors() { while pgrep -f "collect_self_t3.py" >/dev/null; do sleep 20; done; }

say "s2 chain7 の 50 配置評価 (jitter 0、4 タスク、成功は npz にも残す)"
if [ ! -s "$OUT/eval50/rollouts.jsonl" ]; then
  $C --server-url http://127.0.0.1:8400 --start-init 0  --inits 25 --eps-per-init 1 --jitter 0 --seed 0 --out "$OUT/eval50" --resume > "$P/logs/t3side_eval50_a.log" 2>&1 &
  if [ "$NSRV" -ge 2 ]; then $C --server-url http://127.0.0.1:8401 --start-init 25 --inits 25 --eps-per-init 1 --jitter 0 --seed 0 --out "$OUT/eval50" --resume > "$P/logs/t3side_eval50_b.log" 2>&1 & fi
  wait_collectors
  "$PY" - "$OUT/eval50/rollouts.jsonl" <<'EOF'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows: by[r.get("task", "?")[-40:]].append(r)
tot = 0; n = 0
for t, rs in sorted(by.items()):
    ok = sum(1 for r in rs if r.get("ok") or (r.get("done") and not r.get("collided"))); tot += ok; n += len(rs)
    print(f"  {t:42} {ok}/{len(rs)}")
print(f"★ chain7 50配置評価: {tot}/{n} = {100*tot/max(n,1):.1f}%")
EOF
fi

say "s3 自己ロールアウトのラウンド (学習が u40 に進むか $STOP まで)"
round=0
for seed in 31 32 33 34 35 36 37 38 39 40 41 42; do
  [ -f "$STOP" ] && break
  grep -q "u40" "$P/train.log" 2>/dev/null && break
  round=$((round + 1)); jit=$([ $((seed % 2)) = 1 ] && echo 0.03 || echo 0.04)
  echo "--- round $round seed=$seed jitter=$jit $(date '+%H:%M')"
  $C --server-url http://127.0.0.1:8400 --tasks red_mug,two_mugs,yellow_book --start-init 0  --inits 13 --eps-per-init 6 --jitter $jit --seed $seed --out "$OUT/r${seed}_a" --resume > "$P/logs/t3side_r${seed}_a.log" 2>&1 &
  if [ "$NSRV" -ge 2 ]; then $C --server-url http://127.0.0.1:8401 --tasks red_mug,two_mugs,yellow_book --start-init 13 --inits 12 --eps-per-init 6 --jitter $jit --seed $seed --out "$OUT/r${seed}_b" --resume > "$P/logs/t3side_r${seed}_b.log" 2>&1 & fi
  wait_collectors
  # soup は成功配置だけ少量
  $C --server-url http://127.0.0.1:8400 --tasks alphabet_soup --start-init 8 --inits 3 --eps-per-init 4 --jitter 0.02 --seed $seed --out "$OUT/soup${seed}" --resume > "$P/logs/t3side_soup${seed}.log" 2>&1 &
  wait_collectors
  grep -h '"task"' "$P"/logs/t3side_r${seed}_*.log "$P/logs/t3side_soup${seed}.log" 2>/dev/null | cut -c1-140
done

say "s4 退避 (HF data/pool_t3_self_rp2.tar.zst) とサーバ停止"
for f in "$P"/srv_t3_*.pid; do [ -s "$f" ] && kill "$(cat "$f")" 2>/dev/null; done
(cd "$ROOT/pools" && tar --zstd -cf "$ROOT/stage_pool_t3_self_rp2.tar.zst" pool_t3_self_rp2) && ls -la "$ROOT/stage_pool_t3_self_rp2.tar.zst"
export HF_TOKEN=${HF_TOKEN:-$(tr "\0" "\n" </proc/1/environ | sed -n "s/^HF_TOKEN=//p")}
/workspace/venv_boot/bin/python - <<'EOF'
import os
from huggingface_hub import HfApi
p = "/workspace/parc/stage_pool_t3_self_rp2.tar.zst"
HfApi().upload_file(path_or_fileobj=p, path_in_repo="data/pool_t3_self_rp2.tar.zst", repo_id=os.environ["HF_PAYLOAD"], repo_type="dataset")
print("OK: uploaded data/pool_t3_self_rp2.tar.zst", os.path.getsize(p))
EOF
say "T3 副作業完了 (round $round)"
