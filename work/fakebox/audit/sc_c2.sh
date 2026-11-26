source "$(dirname "$0")/lib.sh"
reset
lane c3_train.log LANE=train 'LEGS=r2main r2no90' FAKE_HF_FAIL_DST=adapters/r2main_s0
waitfor 300 $FB/audit/c3_train.log "学習レーン完了" || exit 1
grep -E "HF 退避" $FB/audit/c3_train.log
echo "--- もう一度流す(同じインスタンス、HF は直った)"
lane c4_train.log LANE=train 'LEGS=r2main r2no90'
waitfor 300 $FB/audit/c4_train.log "学習レーン完了" || exit 1
grep -E "HF 退避|s20" $FB/audit/c4_train.log || echo "(再実行では HF 退避を試みない)"
ls $FB/home/data/parc/stamps | grep hfup; ls $FB/hf/kokokmodel__parc2026-models/adapters/
