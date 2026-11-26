#!/bin/zsh
# 評価(policy_server+eval_t3)が動いている間だけ v6 生産シャードを SIGSTOP で
# 一時停止し、評価が終わったら SIGCONT で再開する。進捗は失わない。
paused=0
while pgrep -f "[m]ake_t3_demos" > /dev/null || [ $paused -eq 1 ]; do
  if pgrep -f "policy_server" > /dev/null; then
    if [ $paused -eq 0 ]; then
      pkill -STOP -f "[m]ake_t3_demos" && paused=1
      echo "$(date '+%H:%M') 生産を一時停止(評価中)" >> work/prod_pauser.log
    fi
  else
    if [ $paused -eq 1 ]; then
      pkill -CONT -f "[m]ake_t3_demos" && paused=0
      echo "$(date '+%H:%M') 生産を再開" >> work/prod_pauser.log
    fi
  fi
  sleep 60
done
echo "$(date '+%H:%M') 生産終了につき番人も終了" >> work/prod_pauser.log
