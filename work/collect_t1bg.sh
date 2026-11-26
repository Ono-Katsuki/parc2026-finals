#!/bin/zsh
# T1専用モデルの材料: Background Textures の順方向デモを集める。
#
# なぜ: T1は Light 95.0% でほぼ天井だが **Background は 75.0%** で止まっている
#   (ckpt_18000 実測)。T1の20タスクセットは Light と Background が半々なので、
#   Background を 90% まで持てば T1全体は 85.6% → 93%前後。
#   材料は「無い」のでなく「まだ採っていない」だけ: pool_pi05 に Background は 0ep、
#   LIBERO-plus には 1,076タスクある。
#
# 漏洩対策: T1評価セットの**素タスク13種を除外**し、残る27種から層化して209タスク。
#   IDの完全一致だけで除外すると、今日のT3のように「除外0件・内容一致91%」になる。
#
# ★ T3の収集が終わってから走る(15GB級のモデル同居でMacが詰まる。実測で 53秒/推論 まで落ちた)
set -u
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
EP=${1:-4}
PORT=8035

# ★ 待ち先は**シェル側**にする。python 側で待つと、サーバ起動(約40秒)の間に
#   まだ python が立っておらず素通りして二重起動になる(実測: 7GBのサーバ2本+
#   シミュレータ2本でMacが詰まり、10分間1タスクも進まなかった)。
sleep 60
while pgrep -f "collect_fwd_t3.sh" > /dev/null; do sleep 120; done
echo "T3収集の終了を確認、Background収集を開始 $(date '+%m/%d %H:%M')"

PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port $PORT \
  > work/t1bg_server.log 2>&1 &
SRV=$!
for i in {1..90}; do
  curl -s -o /dev/null http://127.0.0.1:$PORT/ && break
  grep -q Traceback work/t1bg_server.log && { echo "★ サーバ起動失敗"; tail -12 work/t1bg_server.log; kill $SRV; exit 1; }
  sleep 5
done
echo "server 起動 $(date '+%H:%M')"

./venv/bin/python work/collect_fwd_t3.py --tasks work/evalcfg/tc_t1bg.json \
  --out work/pool_t1bg --episodes $EP --server-url http://127.0.0.1:$PORT \
  > work/t1bg_collect.log 2>&1
rc=$?
kill $SRV 2>/dev/null
echo "=== Background収集 終了 rc=$rc $(date '+%m/%d %H:%M') ==="
tail -4 work/t1bg_collect.log
