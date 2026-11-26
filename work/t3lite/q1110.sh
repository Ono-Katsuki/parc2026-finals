#!/bin/zsh
# ★ 11/10 16:15 Mac の直列キュー(メモリ 24GB・ディスク空き 4〜12GB。同居でスワップ → ディスク 1GB まで減って見張りが全部止めた)
#   ph2 の残り → π T2 の速さ確認(spd.sh)→ π の写しを消す → ft11(Qwen 置き場所)→ ph3(順方向の手本)
cd ~/dev/PARC2026_pre; T=work/t3lite; D=work/t2eval/pte
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
say() { echo "$(date '+%H:%M') $* (空き $(free)GB)"; }
until grep -q POOL_HEAD_DONE $T/pool_head2b.log 2>/dev/null || ! ps ax | grep -q "[p]ool_head.py --out work/t3lite/mini17/ph2"; do sleep 30; done
say "ph2 終わり: $(tail -1 $T/pool_head2b.log | cut -c1-80)"; sleep 20
echo "spd q1110" > work/t2eval/.mac_busy
zsh $D/spd.sh > $D/spd.out 2>&1 &
SP=$!; sleep 5; zsh $D/disk_guard.sh > $D/disk_guard.out 2>&1 &
wait $SP; say "spd 終わり: $(tail -1 $D/spd.out | cut -c1-80)"
if grep -q SPD_ALL_DONE $D/spd.out; then
  echo "$(date '+%Y-%m-%d %H:%M') JST Mac work/t2eval/pte/policy(r3t2m4 41k の一時の写し 9.4GB、原本 HF pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip)手元確認が済んだので削除" >> records/2026-10-07/deletion_ledger_hf.txt
  rm -rf work/t2eval/pte/policy; say "π の写しを削除"
fi
[ $(free) -ge 6 ] || { say "空きが 6GB 未満 → ft11 を始めず停止"; exit 1; }
echo "ft11 q1110" > work/t2eval/.mac_busy
( while sleep 30; do [ $(free) -lt 2 ] && { echo "$(date '+%H:%M') ★ ディスク 2GB 未満 → 学習を止める"; pkill -f vlm_ft5.py; pkill -f vlm_ground5.py; break; }; done ) &
GP=$!
zsh $T/ft11c.sh > $T/ft11c.out 2>&1; say "ft11 終わり: $(tail -1 $T/ft11c.out | cut -c1-80)"
kill $GP 2>/dev/null
echo "ph3 q1110" > work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 SENSE_CLIP=.1 SENSE_GATE=.012 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1
caffeinate -i ./venv/bin/python $T/pool_head.py --out $T/mini17/ph3 --fwd 1 > $T/pool_head3.log 2>&1; say "ph3: $(tail -1 $T/pool_head3.log | cut -c1-80)"
rm -f work/t2eval/.mac_busy; echo Q1110_DONE
