#!/bin/zsh
# 人手デモが欠けている 10 シーンに 1 本ずつ入れる(2026-09-09)。
#   借用テンプレートは同じシーン内でフォールバックできるので、1 シーン 1 本で足りる。
#   ★ 1 本ずつ「落とす → npz 化 → hdf5 を消す」。ピーク 1GB 未満に抑える。
#   ★ 変換器(hdf5_to_pool.py)は sim を使わない = 採取・π 学習と競合しない。
cd ~/dev/PARC2026_pre
REPO=yifengzhu-hf/LIBERO-datasets
D=$HOME/dev/libero_demos/libero_90
say() { echo "$(date '+%m/%d %H:%M') $*" }
n=0; ok=0
while read -r rel; do
  [ -z "$rel" ] && continue
  n=$((n+1)); f=$(basename "$rel"); stem=${f%_demo.hdf5}
  if [ -s "work/pool_human/$stem.npz" ]; then say "[$n] 既に npz あり $stem"; continue; fi
  say "[$n] 取得 $f"
  curl -fL -C - --retry 3 --retry-delay 5 -o "$D/$f" \
    "https://huggingface.co/datasets/$REPO/resolve/main/$rel" || { say "  ★ 失敗"; continue; }
  sz=$(du -m "$D/$f" | cut -f1)
  venv/bin/python work/hdf5_to_pool.py --src "$D" --out work/pool_human --per-task 20 \
    > work/logs/h2p_$stem.log 2>&1 || say "  ★ 変換失敗"
  rm -f "$D/$f"
  if [ -s "work/pool_human/$stem.npz" ]; then
    ok=$((ok+1)); say "  ✓ npz $(du -m work/pool_human/$stem.npz | cut -f1)MB (hdf5 ${sz}MB は削除、空き $(df -g / | tail -1 | awk '{print $4}')GB)"
  else
    say "  ★ npz が出来ていない"; tail -3 work/logs/h2p_$stem.log
  fi
done < /tmp/dl_list.txt
echo "$(date '+%Y-%m-%d %H:%M') rm libero_90 の hdf5 $ok 本(各約600MB、npz 化後。HF yifengzhu-hf/LIBERO-datasets から再取得可)" >> ~/deletion_ledger.txt
say "FETCH_DONE $ok/$n"
venv/bin/python - <<'PY'
import re, collections
from pathlib import Path
hum={q.stem for q in Path("work/pool_human").glob("*.npz")}
sc={re.match(r"^((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_",h).group(1) for h in hum if re.match(r"^((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_",h)}
def resolvable(s):
    c=re.sub(r"^[A-E]_","",s)
    if c in hum: return True
    m=re.match(r"^[A-E]_((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_", s)
    return bool(m and m.group(1) in sc)
pool=[p.stem for p in Path("work/t3_pool").glob("*.bddl")]
held={p.stem for p in Path("work/t3_bench2").glob("*.bddl")}
tr=[s for s in pool if s not in held]
print(f"  人手デモのあるシーン {len(sc)}/20")
print(f"  学習候補 {len(tr)} / 採取可 {sum(1 for s in tr if resolvable(s))}")
PY
