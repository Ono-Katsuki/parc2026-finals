#!/bin/zsh
# chain7 完了 → 勝者(chain7 vs chain6=36)の checkpoint で policy_server → 自己ロールアウト収集(2 収集器並走、init を半分ずつ)
# → ゲート集計。負け側の checkpoint は削除(台帳)。学習は回さない(次の chain8 は結果を見て手で組む)。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
export HF_HOME="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache" HF_HUB_CACHE="$HOME/dev/PARC2026_pre/finals_pi/model_weights/hf_cache"
while pgrep -f "queue_chain7.sh|chain_pi_t3_official.sh|eval_t3_policy.py|policy_server.py" > /dev/null; do sleep 60; done
echo "=== chain7 終了 $(date '+%m/%d %H:%M') ==="
S7=$(grep -oE "★ 成功 [0-9]+/100" work/eval_t3official7_official.log 2>/dev/null | grep -oE "[0-9]+/" | tr -d /)
grep -qE "Could not load|without loading" work/t3_official7_server.log 2>/dev/null && { echo "★ chain7 の評価は重み無し(無効)。停止"; exit 1; }
[ -n "$S7" ] || { echo "★ chain7 の成功数が読めない。停止"; exit 1; }
echo "chain7 公式成功 $S7/100 (chain6=36)"
if [ "$S7" -ge 36 ]; then BEST=official7; LOSER=official6; else BEST=official6; LOSER=official7; fi
rm -rf work/sft_t3_${LOSER}/checkpoint
echo "$(date '+%Y-%m-%d %H:%M') rm -rf work/sft_t3_${LOSER}/checkpoint (10.5GB, chain6=36 vs chain7=${S7} の負け側。partial.pt 保持、rebuild_ckpt.py で再構築可)" >> ~/deletion_ledger.txt
echo "収集に使うモデル: sft_t3_${BEST} (sha $(shasum -a 256 work/sft_t3_${BEST}/checkpoint/model.safetensors | cut -c1-16))"
cd finals_pi/model_weights; [ -e policy_v044_orig ] || mv policy policy_v044_orig; rm -f policy; ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_${BEST}/checkpoint" policy; cd ~/dev/PARC2026_pre
PORT=8037
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port $PORT > work/t3_self_server.log 2>&1 &
SRV=$!
for i in {1..90}; do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; grep -q Traceback work/t3_self_server.log && { echo "★ サーバ起動失敗"; tail -12 work/t3_self_server.log; break; }; sleep 5; done
grep -qE "Could not load|without loading" work/t3_self_server.log && { echo "★ サーバが重みを読めていない。収集しない"; kill $SRV; exit 1; }
echo "=== 自己ロールアウト収集開始 $(date '+%m/%d %H:%M') (25 init × 12 ep × 4 タスク、2 収集器) ==="
PARC_FIN=$HOME/dev/PARC2026_final ./venv/bin/python work/collect_self_t3.py --server-url http://127.0.0.1:$PORT \
  --start-init 0 --inits 13 --eps-per-init 12 --jitter 0.03 --seed 1 --out work/pool_t3_self_a --resume > work/collect_self_a.log 2>&1 &
PARC_FIN=$HOME/dev/PARC2026_final ./venv/bin/python work/collect_self_t3.py --server-url http://127.0.0.1:$PORT \
  --start-init 13 --inits 12 --eps-per-init 12 --jitter 0.03 --seed 2 --out work/pool_t3_self_b --resume > work/collect_self_b.log 2>&1 &
wait $!; wait
kill $SRV 2>/dev/null; sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy; cd ~/dev/PARC2026_pre
echo "=== 収集終了 $(date '+%m/%d %H:%M') ==="
grep -h '"task"' work/collect_self_a.log work/collect_self_b.log | cut -c1-170
for d in a b; do ./venv/bin/python work/collect_self_t3.py --gate-report --out work/pool_t3_self_$d | tail -3; done
