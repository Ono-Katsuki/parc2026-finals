source "$(dirname "$0")/lib.sh"
reset
# 10/01 物差しで 1 タスクがその場限りで失敗(RandomizationError)→ 最後の見直しで埋まるか
export FAKE_NMUL=18000
lane rt_train.log LANE=train "LEGS=r2main"
waitfor 600 $FB/audit/rt_train.log "学習レーン完了" || { tail -20 $FB/audit/rt_train.log; exit 1; }
lane rt_eval.log LANE=eval "LEGS=r2main" RUN_AB=0 CKPT_EVAL_LEGS=none FAKE_FAIL_ONCE=KITCHEN_SCENE3
waitfor 600 $FB/audit/rt_eval.log "チェーン完了" || { tail -30 $FB/audit/rt_eval.log; exit 1; }
grep -nE "本に分けて|見直し|★ s60|期待" $FB/audit/rt_eval.log | head -12
for d in $FB/home/data/parc/results/eval_r2main_*; do echo "$(basename $d): $(ls $d | grep -c npz) npz / 失敗の印 $(ls -a $d | grep -c failed_once)"; done
