#!/bin/zsh
# ★ ベース方策の T3 成功率を、**公式と同じ条件で初めて測る**。
#   これまでの「0〜3%」は壊れた測定器の値だった:
#     ① .pruned_init を注入していない(公式4タスクの2つで初期状態が壊れていた)
#     ② ゴールゾーンが公式の 1/8〜1/132 の面積
#     ③ holdout が旧学習データと内容一致91%
#   ①③は今日直り、②は公式タスク側には元から関係ない(公式が広い側)。
#   ここが 10〜15% あるなら、**合成デモをやめて自己ロールアウトで集める**方が簡単で安全。
set -u
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
PORT=8036
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port $PORT > work/base_t3_server.log 2>&1 &
SRV=$!
for i in {1..90}; do
  curl -s -o /dev/null http://127.0.0.1:$PORT/ && break
  grep -q Traceback work/base_t3_server.log && { echo "★ サーバ起動失敗"; tail -12 work/base_t3_server.log; kill $SRV; exit 1; }
  sleep 5
done
echo "server 起動 $(date '+%H:%M')"
PARC_FIN="$HOME/dev/PARC2026_final" ./venv/bin/python work/eval_t3_policy.py \
  --bddl-dir "$HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3" \
  --init-dir "$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3" \
  --server-url http://127.0.0.1:$PORT --limit 0 --episodes "${EPS:-25}" \
  --out work/eval_base_t3_official_fixed.json > work/base_t3_official.log 2>&1
kill $SRV 2>/dev/null
echo "=== 完了 $(date '+%H:%M') ==="; tail -14 work/base_t3_official.log
