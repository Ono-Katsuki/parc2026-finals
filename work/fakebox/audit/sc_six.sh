source "$(dirname "$0")/lib.sh"
reset
# 09/30 最初の組 6 本(トラック別の特化 r2t1 / r2t2 を追加)を通す
export FAKE_NMUL=18000
L="r2main r2no90 r2nohr r2t2 r2t1 r2mode"
lane six_train.log LANE=train "LEGS=$L"
lane six_eval.log LANE=eval "LEGS=$L" RUN_AB=0
waitfor 900 $FB/audit/six_train.log "学習レーン完了" || { tail -20 $FB/audit/six_train.log; exit 1; }
waitfor 900 $FB/audit/six_eval.log "チェーン完了" || { tail -20 $FB/audit/six_eval.log; exit 1; }
echo "学習: $(grep -o 's20 学習 r2[a-z0-9]*' $FB/audit/six_train.log | tr '\n' ' ')"
echo "評価: $(grep -o 's60 T1/T2 対応評価: r2[a-z0-9_]*' $FB/audit/six_eval.log | sed 's/s60 T1\/T2 対応評価: //' | tr '\n' ' ')"
echo "zip・tier1: $(grep -c 's40 zip\|s50 公式評価' $FB/audit/six_eval.log)"
sed -n '/トラック別の特化/,/^## /p' $FB/home/data/parc/results/summary.md | head -12
