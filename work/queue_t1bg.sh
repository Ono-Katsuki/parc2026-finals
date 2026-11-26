#!/bin/zsh
# chain4(公式init起点データの SFT+評価)の完了を待ち、公式4タスクが 0 のままなら F47(Background 教師収集)を先に回す。
# 動いていれば T3 を続ける(人が判断)ので何もしない。
cd ~/dev/PARC2026_pre
while pgrep -f "queue_chain4.sh|chain_pi_t3_official.sh|rh_official.py" > /dev/null; do sleep 120; done
J=work/eval_t3official_official.json
n=$(./venv/bin/python -c "import json,sys; d=json.load(open('$J')); print(sum(1 for e in d if e['done'] and not e.get('collided')))" 2>/dev/null || echo NA)
echo "=== chain4 完了を確認 $(date '+%m/%d %H:%M') 公式4タスク成功=$n ==="
if [ "$n" = "0" ]; then
  echo "T3 は動かず → F47 Background 収集(209タスク×4ep)を開始"
  zsh work/collect_t1bg.sh 4
else
  echo "T3 が動いた(または判定不能: $n) → Background 収集は保留、T3 を続ける"
fi
