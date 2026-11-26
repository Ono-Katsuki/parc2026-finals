#!/bin/zsh
# A 型 81 種の元になる順方向タスクの人手デモを揃える(2026-09-09 夜)。
#   ★ 逆転タスクの初期状態は **順方向デモの終了状態**から作れる(実測: トレイ族が 0/50 → 20/20)。
#     運営の .pruned_init も同じ作り方と推測される(注入すると全物体 0.00mm で安定)。
#     そのため「そのタスクの人手デモ」が要る。シーン単位の借用では足りない。
#   ★ 1 本ずつ「落とす → npz 化 → hdf5 を消す」。ピーク 1.3GB 未満。
cd ~/dev/PARC2026_pre
setopt nullglob
REPO=yifengzhu-hf/LIBERO-datasets
D=$HOME/dev/libero_demos/libero_90
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
n=0; ok=0; ng=0
tot=$(grep -c . /tmp/dl_A.txt)
while read -r rel; do
  [ -z "$rel" ] && continue
  n=$((n+1)); f=$(basename "$rel"); stem=${f%_demo.hdf5}
  [ -s "work/pool_human/$stem.npz" ] && { say "[$n/$tot] 済み $stem"; continue; }
  [ "$(free_gb)" -lt 8 ] && { say "★ 空き $(free_gb)GB。中断"; break; }
  curl -fsL -C - --retry 3 --retry-delay 5 -o "$D/$f" \
    "https://huggingface.co/datasets/$REPO/resolve/main/$rel" || { say "[$n/$tot] ★ DL失敗 $stem"; ng=$((ng+1)); continue; }
  sz=$(du -m "$D/$f" | cut -f1)
  venv/bin/python work/hdf5_to_pool.py --src "$D" --out work/pool_human --per-task 20 \
    > work/logs/h2p_$stem.log 2>&1
  rm -f "$D/$f"
  if [ -s "work/pool_human/$stem.npz" ]; then
    ok=$((ok+1)); say "[$n/$tot] ✓ $stem (${sz}MB→$(du -m work/pool_human/$stem.npz | cut -f1)MB, 空き $(free_gb)GB)"
  else
    ng=$((ng+1)); say "[$n/$tot] ★ 変換失敗 $stem"; tail -2 work/logs/h2p_$stem.log
  fi
done < /tmp/dl_A.txt
echo "$(date '+%Y-%m-%d %H:%M') rm libero_90 の hdf5 $ok 本(npz 化後。HF yifengzhu-hf/LIBERO-datasets から再取得可)" >> ~/deletion_ledger.txt
say "FETCH_A_DONE 成功 $ok / 失敗 $ng / 計 $n"
venv/bin/python - <<'PY'
import json, re
from pathlib import Path
meta=json.loads(Path("work/t3_pool/BENCH.json").read_text())
pool=[p.stem for p in Path("work/t3_pool").glob("*.bddl")]
hum={p.stem for p in Path("work/pool_human").glob("*.npz")}
A=[s for s in pool if meta.get(s,{}).get("mechanism","").startswith("A")]
src={re.sub(r"^[A-E]_","",s) for s in A}
print(f"  A 型 {len(A)} 本 / 人手デモ {len(src & hum)}/{len(src)} 種")
PY
