#!/bin/zsh
# ★ 11/03 t3lite の「軽いチューニング」版(ユーザーの指示): Qwen3.5-0.8B は固定のまま、トークンの特徴に学ぶ注目(問い 4 本)を足す(--text-pool attn)。
#   mac_t3lite.sh の Qwen3.5 平均版の cond3(cond3_q35.json)が出てから学習 → サーバ(ポート 8671)→ cond3 40。mac_t3lite.sh の Qwen2.5 版と並ぶ。
#   usage: nohup zsh work/t3lite/mac_t3lite_attn.sh > work/t3lite/mac_t3lite_attn.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
L=work/t3lite; O=$L/out; PY=./venv/bin/python; PORT=8671; tag=q35attn
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_t3lite_attn: $*"; }
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
FIX=work/evalcfg/r3_instr_fix.json
say "待つ: Qwen3.5 平均版の cond3"
until [ -s $L/cond3_q35.json ]; do grep -q -E "★ 特徴に失敗|★ 配合に失敗" $L/mac_t3lite.log 2>/dev/null && { say "★ 本番の手順が失敗 → 止める"; exit 1; }; sleep 60; done
if [ ! -f $O/head_$tag.pt ]; then
  say "学習 $tag"
  $PY oft_gpu/t3lite.py train --out $O --qwen Qwen/Qwen3.5-0.8B --qwen-layer 12 --head head_$tag.pt --text-pool attn --n-q 4 --epochs 15 --batch 2048 --lr 1e-3 || { say "★ 学習に失敗"; exit 1; }
fi
R=$L/cond3_$tag.json
if [ ! -s $R ]; then
  say "サーバ $tag → cond3"
  $PY oft_gpu/t3lite.py serve --out $O --head head_$tag.pt --port $PORT --instr-fix $FIX > $L/srv_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback $L/srv_$tag.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバが起動しない"; tail -5 $L/srv_$tag.log; kill $SP 2>/dev/null; exit 1; }
  $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 \
      --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --out $R > $L/eval_cond3_$tag.log 2>&1
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
fi
./venv/bin/python - "$R" <<'PYS'
import json, sys
r = json.load(open(sys.argv[1]))
ok = sum(1 for x in r if x.get("done") and not x.get("collided"))
print(f"  cond3 {ok}/{len(r)}・step 中央 {sorted(x.get('steps', 300) for x in r)[len(r) // 2] if r else '-'}")
PYS
say "MAC_T3LITE_ATTN_DONE"
