source "$(dirname "$0")/lib.sh"
reset
# 09/30 本命 3 本(r2eb = r2main の続き、r2t1eb / r2t2eb = 特化の続き)。最初の組 6 本の後に、optimizer.pt が消えていても HF から戻して続くか
export FAKE_NMUL=18000
L="r2main r2no90 r2nohr r2t2 r2t1 r2mode"
lane eb0_train.log LANE=train "LEGS=$L"
lane eb0_eval.log LANE=eval "LEGS=$L" RUN_AB=0
waitfor 900 $FB/audit/eb0_train.log "学習レーン完了" || { tail -20 $FB/audit/eb0_train.log; exit 1; }
waitfor 900 $FB/audit/eb0_eval.log "チェーン完了" || { tail -20 $FB/audit/eb0_eval.log; exit 1; }
rm -f $FB/home/data/parc/adapters/r2t2_s0/optimizer.pt   # zip の前の片付けで消えた場合(HF には有る)
echo "hfup の印: $(ls $FB/home/data/parc/stamps | grep hfup_adapters | tr '\n' ' ')"
E="r2t2eb r2t1eb r2eb"
lane eb1_train.log LANE=train "LEGS=$E" R2_EPOCH_FROM=r2main
lane eb1_eval.log LANE=eval "LEGS=$E" R2_EPOCH_FROM=r2main RUN_AB=0
waitfor 1500 $FB/audit/eb1_train.log "学習レーン完了" || { tail -30 $FB/audit/eb1_train.log; exit 1; }
waitfor 1500 $FB/audit/eb1_eval.log "チェーン完了" || { tail -30 $FB/audit/eb1_eval.log; exit 1; }
grep -E "s20 学習|続きから|optimizer.pt|--epochs|本命|★" $FB/audit/eb1_train.log | grep -v "^step" | head -20
echo "--- 評価レーン"
grep -E "s30 soup|s50 公式評価|s60 T1/T2 対応評価|s65|zip 方針|s75" $FB/audit/eb1_eval.log | head -30
ls $FB/home/data/parc/zips/
sed -n '/本命どうし/,$p' $FB/home/data/parc/results/summary.md
