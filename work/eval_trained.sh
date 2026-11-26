#!/bin/zsh
# 学習済み 29 タスクでの暗記率評価(2026-09-10 朝)。チェーン(night3)の完了後に走らせ、終わったら AGENTS_GO を置く。
#   公式 4 タスクは学習集合にほぼ入っていない(tray/red mug は採取失敗)ので、公式評価は汎化の物差しでしかない。
#   「覚えたタスクでの成功率」は別に測る必要がある。初期状態は採取と同じ work/t3_pool_init(順方向終了状態)を注入。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }
while ! grep -q NIGHT3_DONE work/logs/night3.log 2>/dev/null; do sleep 60; done
while ps -Ao args= | grep -qE "^[^ ]*python[^ ]* (finals_pi/policy_server.py|work/eval_t3_policy.py)"; do sleep 30; done
say "=== 学習済みタスクの暗記率評価(29 タスク × 3 本、init 注入) ==="
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy; ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_broad/checkpoint" policy
cd ~/dev/PARC2026_pre
PORT=8038
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port $PORT > work/t3_broad_server2.log 2>&1 &
SRV=$!
for i in {1..90}; do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; grep -q Traceback work/t3_broad_server2.log && { say "★ サーバ起動失敗"; tail -12 work/t3_broad_server2.log; break; }; sleep 5; done
PARC_FIN="$HOME/dev/PARC2026_final" ./venv/bin/python work/eval_t3_policy.py \
  --bddl-dir work/t3_pool/train --init-dir work/t3_pool_init --only-solved work/logs/trained_stems \
  --server-url http://127.0.0.1:$PORT --limit 0 --episodes 3 \
  --out work/eval_t3broad_trained.json > work/eval_t3broad_trained.log 2>&1 < /dev/null
say "評価 rc=$?"
kill $SRV 2>/dev/null; sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
tail -n 6 work/eval_t3broad_trained.log
touch work/logs/AGENTS_GO
say "TRAINED_EVAL_DONE(AGENTS_GO を置いた)"
