#!/bin/zsh
# T3の素材になる**順方向**デモを集める。
#
# 監査(2026-09-01)で判明したこと:
#   逆転デモを作れなかったのはゲートでも生成器でもなく、**順方向デモが無かった**から。
#   pool_pi05 の T3化できる素タスクは 16種・置き場3種だけで、公式T3が使う
#   tray / shelf は 0本。一方 libero_90/libero_10 には初期状態つきで
#   **80素タスク・置き場19種**(tray 8 / shelf 8 を含む)が存在する。
#   これらは LIBERO-plus の task_classification.json に載っていないだけで、
#   bddl も pruned_init も揃っている → 自前の tc を渡せば既存の収集器で回る。
#
# 使い方:  zsh work/collect_fwd_t3.sh [エピソード数]
set -u
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
EP=${1:-4}
PORT=8034
OUT=work/pool_t3_fwd

if [ -L finals_pi/model_weights/policy ]; then
  echo "★ policy が symlink。素の v044 が復元されていない"; exit 1
fi
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port $PORT \
  > work/fwd_t3_server.log 2>&1 &
SRV=$!
for i in {1..90}; do
  curl -s -o /dev/null http://127.0.0.1:$PORT/ && break
  grep -q Traceback work/fwd_t3_server.log && { echo "★ サーバ起動失敗"; tail -12 work/fwd_t3_server.log; kill $SRV; exit 1; }
  sleep 5
done
echo "server 起動 $(date '+%H:%M')"

# ★ collect_dpo.py の HTTP 経路はルートに独自JSONをPOSTする自作サーバ向けで、
#   提出物と同じ /reset・/act のサーバとは話が通じない(404を実測)。専用の収集器を使う。
./venv/bin/python work/collect_fwd_t3.py --episodes $EP --out $OUT \
  --server-url http://127.0.0.1:$PORT > work/fwd_t3_collect.log 2>&1
rc=$?
kill $SRV 2>/dev/null
echo "=== 収集終了 rc=$rc $(date '+%H:%M') ==="
tail -4 work/fwd_t3_collect.log
# 置き場の種類ごとに成功本数を出す(件数でなく種類を見る)
./venv/bin/python - <<'PY'
import glob, json, collections
import numpy as np
rows = collections.Counter(); ok = collections.Counter()
for f in glob.glob("work/pool_t3_fwd/*.npz"):
    try: m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    except Exception: continue
    h = m.get("category", "?").replace("T3fwd:", "")
    rows[h] += len(m["episodes"])
    ok[h] += sum(1 for e in m["episodes"] if e.get("success"))
print(f"\n--- 置き場ごとの成功 ({len(rows)} 種) ---")
for h, n in rows.most_common():
    print(f"  {ok[h]:4d}/{n:4d}  {h}")
print(f"合計 {sum(ok.values())}/{sum(rows.values())} 成功")
PY
