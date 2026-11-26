#!/bin/zsh
# f5rep を**公式 4 タスク × pruned_init あり**で測る(2026-09-09)。採点と同じ条件。
#   我々のベンチは初期状態を自前サンプルしており、この条件だけで 81%→25% 落ちる。
#   f5rep は「近づくが完遂しない」段階(20タスク中 9 で物体が動いた)なので、
#   初期状態が整えば完遂に変わるかを見る。0/16 なら提出物の差し替えは無意味と確定する。
#   ★ 採取と同居させない(今日メモリ枯渇で sysmond が落ち、待機ロジックが全部壊れた)。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} END{printf "%d", f*ps/1073741824}' }

say "1) 夜間チェーンを止める(採取は CHOSEN.json で再開できる)"
pkill -f "run_night[.]sh"; pkill -f "harvest_search[.]py"; pkill -f "rh_official[.]py"; sleep 3
rm -f work/logs/night.lock
say "   空き $(free_gb)GB / メモリ free $(mem_gb)GB"

say "2) f5rep を展開"
rm -rf work/f5off; mkdir -p work/f5off
unzip -q -o ~/Downloads/sub_t12_f5rep27000.zip -d work/f5off || { say "★ 展開失敗"; exit 1; }
say "   空き $(free_gb)GB"
work/venv_oft/bin/python work/f5off/policy_server.py --port 8016 > work/logs/srv_f5off.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  curl -s -o /dev/null --max-time 5 http://127.0.0.1:8016/ && break
  grep -q Traceback work/logs/srv_f5off.log && { say "★ 起動失敗"; tail -12 work/logs/srv_f5off.log; exit 1; }
  sleep 5
done
say "   サーバ起動 / メモリ free $(mem_gb)GB"

say "3) 公式 4 タスク × 4ep(pruned_init あり = 採点と同条件)"
venv/bin/python work/eval_t3_policy.py \
  --bddl-dir "$HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3" \
  --init-dir "$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3" \
  --server-url http://127.0.0.1:8016 --limit 0 --episodes 4 --max-steps 300 \
  --out work/logs/f5rep_official4.json > work/logs/f5rep_official4.log 2>&1
kill $SRV 2>/dev/null; sleep 5
rm -rf work/f5off
echo "$(date '+%Y-%m-%d %H:%M') rm work/f5off (15GB、f5rep の展開物。Downloads の zip から再作成可)" >> ~/deletion_ledger.txt

say "=== 結果 ==="
grep -vE "gym|Gymnasium|migration|robosuite WARNING" work/logs/f5rep_official4.log | grep -E "累計|★ 成功|done が立った|step 使い切り|EE が物体|掴めた"
venv/bin/python - <<'PY2'
import json, os
f="work/logs/f5rep_official4.json"
if os.path.exists(f):
    r=json.load(open(f))
    ok=sum(x['done'] and not x['collided'] for x in r)
    print(f"\n  f5rep 公式4本(pruned_init あり) {ok}/{len(r)}")
    print(f"  提出中の t3oft 45k は同条件で 13/16 = 81%")
    print("  → " + ("0 本。差し替えは無意味と確定" if ok==0 else f"{ok} 本入った。差し替えに根拠あり"))
PY2

say "4) 夜間チェーンを再開"
nohup zsh work/run_night.sh > work/logs/night.log 2>&1 &
say "F5OFF_DONE"
