#!/bin/zsh
# 機械を空にして f5rep を測る(2026-09-09、3 回目)。
#   前回の失敗は機械の限界でなく、止め損ねた π 学習が裏で走っていたため。
#   ★ 単独で回す。番犬つき(ディスク 5GB を切ったら中断)。
#   1) 公式 4 タスク × 4ep + pruned_init  ← 採点と同条件。差し替え判断はこれで決まる
#   2) 生成ベンチの残り(chunk 5-7、14 タスク)  ← 20 タスクの比較を 34 に広げる
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob   # ★ 空 glob でスクリプトが止まる(2026-09-09 に再度踏んだ)
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} END{printf "%d", f*ps/1073741824}' }

# ★ ps aux は**自分のコマンド列**も見えるので、スクリプト本文に書いた名前に自爆する
#   (実測 2026-09-09。memory の「pkill -f 自爆」と同じ型)。
#   python が実際に実行している行だけを見る。
busy=$(ps -Ao args= | grep -E "^[^ ]*python[^ ]* .*(train_sft_pi05|harvest_search|rh_official|make_pool_init)" | head -1)
[ -n "$busy" ] && { say "★ 学習/採取が動いている: ${busy:0:70}。中止"; exit 1; }
say "機械は空。空き $(free_gb)GB / メモリ free $(mem_gb)GB"

rm -rf work/f5eval; mkdir -p work/f5eval
unzip -q -o ~/Downloads/sub_t12_f5rep27000.zip -d work/f5eval || { say "★ 展開失敗"; exit 1; }
work/venv_oft/bin/python work/f5eval/policy_server.py --port 8017 > work/logs/srv_f5eval.log 2>&1 &
SRV=$!
cleanup() { kill $SRV 2>/dev/null; sleep 5; rm -rf work/f5eval
  echo "$(date '+%Y-%m-%d %H:%M') rm work/f5eval (15GB、f5rep 展開物。Downloads の zip から再作成可)" >> ~/deletion_ledger.txt; }
trap 'say "★ 中断"; cleanup; exit 1' INT TERM
for i in $(seq 1 150); do
  curl -s -o /dev/null --max-time 5 http://127.0.0.1:8017/ && break
  grep -q Traceback work/logs/srv_f5eval.log && { say "★ 起動失敗"; tail -12 work/logs/srv_f5eval.log; cleanup; exit 1; }
  sleep 5
done
say "サーバ起動 / 空き $(free_gb)GB / メモリ free $(mem_gb)GB"

# 番犬: ディスクが 5GB を切ったら全部止める
( while :; do sleep 60; [ "$(free_gb)" -lt 5 ] && { echo "$(date '+%m/%d %H:%M') ★ 番犬: 空き $(free_gb)GB。中断"; pkill -f "eval_t3_policy[.]py"; kill $SRV; break; }; done ) &
WD=$!

say "1) 公式 4 タスク × 4ep(pruned_init あり = 採点と同条件)"
venv/bin/python work/eval_t3_policy.py \
  --bddl-dir "$HOME/dev/PARC2026_final/compe/t3/assets/bddl_files/libero_t3" \
  --init-dir "$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3" \
  --server-url http://127.0.0.1:8017 --limit 0 --episodes 4 --max-steps 300 \
  --out work/logs/f5rep_official4.json > work/logs/f5rep_official4.log 2>&1
say "--- 公式4本の結果 ---"
grep -vE "gym|Gymnasium|migration|robosuite WARNING" work/logs/f5rep_official4.log | grep -E "累計|★ 成功|done が立った|step 使い切り|掴めた"
say "  空き $(free_gb)GB / メモリ free $(mem_gb)GB"

say "2) 生成ベンチの残り(chunk 5-7)"
CH=work/logs/chunks_f5bench
files=(${(f)"$(ls work/t3_bench/*.bddl)"}); i=21; k=4
while (( i <= ${#files} )); do
  k=$((k+1)); d=$CH/c$k; mkdir -p $d; rm -f $d/*.bddl
  for f in ${files[$i,$((i+4))]}; do ln -sf "$PWD/$f" "$d/"; done
  venv/bin/python work/eval_t3_policy.py --bddl-dir $d --server-url http://127.0.0.1:8017 \
    --limit 0 --episodes 1 --max-steps 300 --out $CH/f5_c$k.json > $CH/f5_c$k.log 2>&1
  say "  chunk $k $(grep -oE '★ 成功 [0-9]+/[0-9]+' $CH/f5_c$k.log | tail -1) / 空き $(free_gb)GB"
  i=$((i+5))
done
kill $WD 2>/dev/null; cleanup
say "F5_EVAL_DONE"
