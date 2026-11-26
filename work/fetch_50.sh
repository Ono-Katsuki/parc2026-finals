#!/bin/zsh
# 採取済みタスクの順方向人手デモを 20 → 50 本に増やす(2026-09-10 深夜、「多様性と速度も妥協しない」)。
#   初期配置は順方向デモの終了状態から作るので、配置 50 個にはデモ 50 本が要る。
#   1 本ずつ「落とす(1.2GB) → 別ディレクトリに npz 化(per-task 50) → 20 本版を退避して差し替え → hdf5 を消す」。
cd ~/dev/PARC2026_pre
setopt nullglob
REPO=yifengzhu-hf/LIBERO-datasets
D=$HOME/dev/libero_demos/libero_90; mkdir -p $D work/pool_human50 work/pool_human_bak20
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
# 対象: CHOSEN で harvested のタスクの順方向 stem のうち、人手デモが 50 本未満のもの
venv/bin/python - > /tmp/dl_50.txt <<'PY'
import json, re, glob, numpy as np
from pathlib import Path
m = {}
for f in ["work/pool_t3_broad/CHOSEN.json"] + glob.glob("work/logs/nshard*/CHOSEN.json"):
    if Path(f).exists():
        for k, v in json.loads(Path(f).read_text()).items():
            if v.get("harvested"): m[k] = v
seen = set()
for s in sorted(m):
    src = re.sub(r"^[A-E]_", "", s)
    if src in seen: continue
    seen.add(src)
    p = Path("work/pool_human") / f"{src}.npz"
    if not p.exists(): continue
    n = sum(1 for k in np.load(p, allow_pickle=True).files if k.startswith("initstate_"))
    if n < 50: print(f"libero_90/{src}_demo.hdf5")
PY
tot=$(grep -c . /tmp/dl_50.txt); say "対象 $tot 本"; n=0; ok=0; ng=0
while read -r rel; do
  [ -z "$rel" ] && continue
  n=$((n+1)); f=$(basename "$rel"); stem=${f%_demo.hdf5}
  [ -s "work/pool_human50/$stem.npz" ] && { say "[$n/$tot] 済み $stem"; continue; }
  [ "$(free_gb)" -lt 8 ] && { say "★ 空き $(free_gb)GB。中断"; break; }
  curl -fsL -C - --retry 3 --retry-delay 5 -o "$D/$f" \
    "https://huggingface.co/datasets/$REPO/resolve/main/$rel" || { say "[$n/$tot] ★ DL失敗 $stem"; ng=$((ng+1)); rm -f "$D/$f"; continue; }
  sz=$(du -m "$D/$f" | cut -f1)
  venv/bin/python work/hdf5_to_pool.py --src "$D" --out work/pool_human50 --per-task 50 \
    < /dev/null > work/logs/h2p50_$stem.log 2>&1
  rm -f "$D/$f"
  if [ -s "work/pool_human50/$stem.npz" ]; then
    cp -n "work/pool_human/$stem.npz" "work/pool_human_bak20/$stem.npz"
    cp "work/pool_human50/$stem.npz" "work/pool_human/$stem.npz"
    ok=$((ok+1)); say "[$n/$tot] ✓ $stem (${sz}MB→$(du -m work/pool_human/$stem.npz | cut -f1)MB, 空き $(free_gb)GB)"
  else
    ng=$((ng+1)); say "[$n/$tot] ★ 変換失敗 $stem"; tail -2 work/logs/h2p50_$stem.log
  fi
done < /tmp/dl_50.txt
echo "$(date '+%Y-%m-%d %H:%M') rm libero_90 の hdf5 $ok 本(50本版 npz 化後。20本版は work/pool_human_bak20 に退避。HF から再取得可)" >> ~/deletion_ledger.txt
say "FETCH_50_DONE 成功 $ok / 失敗 $ng / 計 $n"
