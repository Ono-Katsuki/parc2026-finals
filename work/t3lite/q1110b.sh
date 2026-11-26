#!/bin/zsh
# ★ 11/10 18:56 Mac の直列キューの続き: ft11(Qwen 置き場所・単独)→ ph3(順方向の手本)。T1/T2 の速さ確認(spd/spd2/spd3)は済み・π の写しは削除済み
cd ~/dev/PARC2026_pre; T=work/t3lite
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
say() { echo "$(date '+%H:%M') $* (空き $(free)GB)"; }
[ $(free) -ge 6 ] || { say "空きが 6GB 未満 → 停止"; exit 1; }
echo "ft11 q1110b" > work/t2eval/.mac_busy
( while sleep 30; do [ $(free) -lt 2 ] && { echo "$(date '+%H:%M') ★ ディスク 2GB 未満 → 学習を止める"; pkill -f vlm_ft5.py; pkill -f vlm_ground5.py; break; }; done ) &
GP=$!
zsh $T/ft11c.sh > $T/ft11c.out 2>&1; say "ft11 終わり: $(tail -1 $T/ft11c.out | cut -c1-80)"
kill $GP 2>/dev/null
echo "ph3 q1110b" > work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 SENSE_CLIP=.1 SENSE_GATE=.012 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1
caffeinate -i ./venv/bin/python $T/pool_head.py --out $T/mini17/ph3 --fwd 1 > $T/pool_head3.log 2>&1; say "ph3: $(tail -1 $T/pool_head3.log | cut -c1-80)"
rm -f work/t2eval/.mac_busy; echo Q1110_DONE
