#!/bin/zsh
# ★ 11/06 see の 2 回目: 5cm 刻みの答え・1,500 例。学習済みの例と学習外の例で試験。
cd ~/dev/PARC2026_pre
L=work/t2eval/.mac_busy; while [ -f $L ]; do sleep 60; done; echo "see_ft2 $$" > $L
export SEE_FMT=bins PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
caffeinate -i ./venv/bin/python work/t3lite/see_ft.py Qwen/Qwen3.5-0.8B work/t3lite/see_b08 --n 1500 --save-every 99999
./venv/bin/python - <<'P'
import json,random
ex=[json.loads(l) for l in open('work/t3lite/see_ds/train.jsonl')];random.Random(0).shuffle(ex);s=ex[:1500];random.Random(1).shuffle(s)
open('work/t3lite/see_ds/seen.jsonl','w').write(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in s[:100]))
P
for sp in seen test; do echo "== $sp"; ./venv/bin/python work/t3lite/see_eval.py Qwen/Qwen3.5-0.8B --adapter work/t3lite/see_b08 --split $sp --n 100 --out work/t3lite/see_b_$sp.json 2>&1 | grep -E '^(例|種類|all|far|near|after)|Error'; done
rm -f $L; echo SEE_RUN2_DONE
