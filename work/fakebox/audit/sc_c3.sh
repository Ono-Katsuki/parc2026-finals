source "$(dirname "$0")/lib.sh"
reset
# c3: persist は済み、アダプタの HF 退避(hf_up)の最中に死ぬ
lane c5_train.log LANE=train 'LEGS=r2main r2no90' FAKE_HF_SLOW_DST=adapters/r2main_s0 FAKE_HF_SLEEP=30
waitfor 120 $FB/hf.log "slow upload start adapters/r2main_s0" || exit 1
newinst
echo "--- S3: $(ls $FB/s3/parc/stamps | grep -E 's20|hfup' | tr '\n' ' ') / adapters: $(ls $FB/s3/parc/adapters | tr '\n' ' ')"
lane c6_train.log LANE=train 'LEGS=r2main r2no90'
waitfor 300 $FB/audit/c6_train.log "学習レーン完了" || exit 1
grep -E "HF 退避|s20 学習 r2main|HF" $FB/audit/c6_train.log | grep -v ckpt_push
echo "--- 印: $(ls $FB/home/data/parc/stamps | grep hfup | tr '\n' ' ')"
echo "--- HF の adapters/r2main_s0 直下: $(ls $FB/hf/kokokmodel__parc2026-models/adapters/r2main_s0 | tr '\n' ' ')"
