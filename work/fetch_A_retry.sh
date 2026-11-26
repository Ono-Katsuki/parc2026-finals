#!/bin/zsh
# 1 巡目のデモ取得が終わったあと、取り漏らし(libero_10 のパス違い等)を拾い直す。
cd ~/dev/PARC2026_pre
setopt nullglob
REPO=yifengzhu-hf/LIBERO-datasets
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
say "1 巡目の完了を待つ"
while ! grep -q FETCH_A_DONE work/logs/fetch_A.log 2>/dev/null; do sleep 30; done
say "1 巡目 完了。取り漏らしを拾う"
n=0; ok=0
while read -r rel; do
  [ -z "$rel" ] && continue
  f=$(basename "$rel"); stem=${f%_demo.hdf5}; suite=$(dirname "$rel")
  [ -s "work/pool_human/$stem.npz" ] && continue
  [ "$(free_gb)" -lt 8 ] && { say "★ 空き $(free_gb)GB。中断"; break; }
  n=$((n+1))
  D=$HOME/dev/libero_demos/$suite; mkdir -p "$D"
  curl -fsL -C - --retry 3 --retry-delay 5 -o "$D/$f" \
    "https://huggingface.co/datasets/$REPO/resolve/main/$rel" || { say "  ★ DL失敗 $stem"; continue; }
  venv/bin/python work/hdf5_to_pool.py --src "$D" --out work/pool_human --suite "$suite" --per-task 20 \
    > work/logs/h2p_$stem.log 2>&1
  rm -f "$D/$f"
  if [ -s "work/pool_human/$stem.npz" ]; then ok=$((ok+1)); say "  ✓ $stem (空き $(free_gb)GB)"
  else say "  ★ 変換失敗 $stem"; tail -2 work/logs/h2p_$stem.log; fi
done < /tmp/dl_A.txt
say "RETRY_DONE 成功 $ok / 試行 $n"
venv/bin/python - <<'PY'
import json, re
from pathlib import Path
meta=json.loads(Path("work/t3_pool/BENCH.json").read_text())
pool=[p.stem for p in Path("work/t3_pool").glob("*.bddl")]
hum={p.stem for p in Path("work/pool_human").glob("*.npz")}
A=[s for s in pool if meta.get(s,{}).get("mechanism","").startswith("A")]
src={re.sub(r"^[A-E]_","",s) for s in A}
print(f"  ★ A 型 {len(A)} 本 / 人手デモ {len(src & hum)}/{len(src)} 種")
PY
