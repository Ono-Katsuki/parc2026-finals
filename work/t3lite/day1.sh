#!/bin/zsh
# ★ 11/07 直列・失敗で止まる。補正器(全 5 データ)→ 先生の規則で測る → Qwen 全データ
set -e
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; D=work/t3lite/refd; L=work/t2eval/.mac_busy
while [ -f $L ]; do sleep 30; done; echo "day1 $$" > $L; trap 'rm -f $L' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
caffeinate -i $PY work/t3lite/scan_npz.py
export PYTHONPATH=work/t3lite
caffeinate -i $PY work/t3lite/dino_feats.py --data $D/s1,$D/s2,$D/s3,$D/b1,$D/m1 --out $D/dino2.npz --frames 90000 > $D/dino2.log 2>&1; tail -1 $D/dino2.log | cut -c1-80
caffeinate -i $PY work/t3lite/refine_dino.py --feats $D/dino2.npz --out $D/dref3.pt --epochs 14 --drop .15 > $D/dtrain3.log 2>&1; grep 課題外 $D/dtrain3.log | tail -1 | cut -c1-210; grep 別init $D/dtrain3.log | tail -1 | cut -c1-210
caffeinate -i $PY work/t3lite/refine_dino.py --feats $D/dino2.npz --out $D/dref4.pt --epochs 14 --drop .15 --abs > $D/dtrain4.log 2>&1; grep 課題外 $D/dtrain4.log | tail -1 | cut -c1-210; grep 別init $D/dtrain4.log | tail -1 | cut -c1-210
unset PYTHONPATH
for r in dref3 dref4; do echo "== $r"; REF=$r zsh work/t3lite/sense_teacher.sh > $D/st_$r.txt 2>&1; cut -c1-110 $D/st_$r.txt; if grep -q "成功 0/0\|成功 /" $D/st_$r.txt; then echo "件数 0 で停止"; exit 1; fi; done
rm -f $L; trap - EXIT
zsh work/t3lite/qwen_all.sh
test -f work/t3lite/ft7_q08/adapter_config.json
echo DAY1_DONE
