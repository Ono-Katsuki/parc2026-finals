#!/bin/bash
# v4 の eval7 完了を待ち、サーバを v5（提出物そのもの）に差し替えて同条件で回す。
#
# ★ 設定は /tmp に置かない。2026-08-14 の再起動で消えて評価が中断した。
# ★ 評価対象は submission_oft_v5.zip を展開したもの。
#   手元で LoRA をマージし直した版は CRC が一致しなかった（bf16 の丸め順序が
#   環境で変わる）ので使わない。
set -uo pipefail
H="$HOME/dev/PARC2026_pre"
CFG="$H/work/evalcfg"

while pgrep -f 'collect_dpo.py 4 70' > /dev/null; do sleep 60; done
echo "=== v4 完了 $(date +%H:%M:%S)。サーバを v5 に差し替える ==="
pkill -f 'mps_adapter.py' || true
sleep 10

cd "$H/work/mps_v5"
nohup "$H/oft/venv/bin/python" "$CFG/mps_adapter.py" \
  --pkg "$H/work/mps_v5" --port 8210 > "$CFG/adapter_v5.log" 2>&1 &
for i in $(seq 1 120); do
  grep -q 'ウォームアップ完了' "$CFG/adapter_v5.log" && break
  grep -q 'Traceback' "$CFG/adapter_v5.log" && { echo "★ v5 サーバ起動失敗"; exit 1; }
  sleep 10
done
echo "=== v5 サーバ起動 $(date +%H:%M:%S) ==="

rm -rf "$H/work/eval7_v5"
"$CFG/run_eval7_mps.sh" eval7_v5
echo "=== 全評価完了 $(date +%H:%M:%S) ==="
