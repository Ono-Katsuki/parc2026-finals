#!/bin/bash
# 収集の状態を1画面で出す。数日走るので、これだけ見れば判断できるようにする。
cd "$HOME/dev/PARC2026_pre"
echo "=== $(date '+%m/%d %H:%M:%S') ==="
if pgrep -f "collect_dpo.py 4 1[04]" > /dev/null; then
  echo "収集        実行中"
else
  echo "収集        ★停止している → 下の再開コマンドを実行"
fi
pgrep -f "caffeinate -is" > /dev/null && echo "スリープ抑止  有効" || echo "スリープ抑止  ★無効"
echo "空き        $(df -g /System/Volumes/Data | tail -1 | awk '{print $4}') GB（8GB で自動停止）"
./venv/bin/python - <<'PY'
import json, numpy as np
from collections import Counter
from pathlib import Path
d = Path('work/pool_pi05')
eps, cat = [], Counter()
for p in d.glob('*.npz'):
    m = json.loads(str(np.load(p, allow_pickle=True)['meta']))
    eps += m['episodes']; cat[m.get('category')] += 1
if not eps:
    print('データ        まだ無し'); raise SystemExit
n = len(eps); s = sum(e['success'] for e in eps)
print('タスク      %d  /  エピソード %d 本' % (sum(cat.values()), n))
print('成功        %d 本 (%.1f%%)   衝突 %.1f%%'
      % (s, 100*s/n, 100*sum(e['collided'] for e in eps)/n))
for c, k in cat.most_common():
    print('  %-24s %5d タスク' % (c, k))
PY
echo
echo "ログ        tail -f work/evalcfg/pool_pi05.log"
echo "再開        cd ~/dev/PARC2026_pre && nohup caffeinate -is ./work/evalcfg/run_pool_pi05.sh > work/evalcfg/pool_pi05.log 2>&1 &"
