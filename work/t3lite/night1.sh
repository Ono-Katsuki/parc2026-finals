#!/bin/zsh
# ★ 11/07 夜の連鎖(直列。Qwen は MPS 17GB で sim と同居できない)
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; D=work/t3lite/refd; L=work/t2eval/.mac_busy
until grep -q REFINE_BROAD_DONE work/t3lite/refine_broad.log; do sleep 30; done
echo "night1 $$" > $L; export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=work/t3lite
rm -f $D/dino.npz; echo "$(date +%F) work/t3lite/refd/dino.npz 2.5GB 自前の派生特徴(s1-3 から再生成可)" >> records/2026-10-07/deletion_ledger_hf.txt
caffeinate -i $PY work/t3lite/dino_feats.py --data $D/s1,$D/s2,$D/s3,$D/b1,$D/m1 --out $D/dino2.npz --frames 90000 > $D/dino2.log 2>&1; tail -1 $D/dino2.log | cut -c1-80
caffeinate -i $PY work/t3lite/refine_dino.py --feats $D/dino2.npz --out $D/dref3.pt --epochs 14 --drop .15 > $D/dtrain3.log 2>&1; grep 課題外 $D/dtrain3.log | tail -1 | cut -c1-210; grep 別init $D/dtrain3.log | tail -1 | cut -c1-210
caffeinate -i $PY work/t3lite/refine_dino.py --feats $D/dino2.npz --out $D/dref4.pt --epochs 14 --drop .15 --abs > $D/dtrain4.log 2>&1; grep 課題外 $D/dtrain4.log | tail -1 | cut -c1-210; grep 別init $D/dtrain4.log | tail -1 | cut -c1-210
unset PYTHONPATH; export J=1; for r in dref3 dref4; do REF=$r zsh work/t3lite/sense_teacher.sh 2>&1 | cut -c1-110; done
rm -f $L; zsh work/t3lite/qwen_all.sh; echo NIGHT1_DONE
