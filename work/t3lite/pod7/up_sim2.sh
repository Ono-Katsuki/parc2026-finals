#!/bin/zsh
# ★ 11/20 持ち込みその 2(up_sim.sh の後): 評価の台本・本選リポ・init・課題・提出の形(測定用の写し s6q_ft23b。重みは実体を 1 回ずつ)。印 UP2_DONE
O=$(cat "/tmp/scratchpad/sshopt"); H="ssh ${=O} -p 38422 root@POD_IP"
until grep -q UP_DONE $HOME/dev/PARC2026_pre/work/t3lite/pod7/up_sim.out 2>/dev/null; do sleep 15; done
cd $HOME/dev || exit 1
tar cf - --exclude '.git' --exclude '__pycache__' PARC2026_final | ${=H} 'cd /root/sim && tar xf -' || exit 1
cd $HOME/dev/PARC2026_pre || exit 1
tar chf - --exclude '__pycache__' --exclude 'model_weights/qwen' --exclude 'model_weights/qwen_place' --exclude 'model_weights/qwen_fx' --exclude 'model_weights/qwen_req' --exclude 'model_weights/dinov2' work/eval_t3_policy.py work/t3sub_s6q_ft23b work/t3_gtr_init_h work/t3_u55_init_h work/t3sub/cs_0 work/t3sub/cs_1 work/t3sub/offb work/t3sub/g17_u40_0 work/t3sub/g17_u40_1 work/t3_train/BENCH.json | ${=H} 'mkdir -p /root/sim/pre && cd /root/sim/pre && tar xf -' || exit 1
echo "$(date +%H:%M) 小物 済み"
cd $HOME/dev/PARC2026_pre/work || exit 1
tar cf - -C t3sub_t/model_weights dinov2 -C $HOME/dev/PARC2026_pre/work/t3lite bake_ft23b -C $HOME/dev/PARC2026_pre/work/t3sub_g/model_weights qwen_fx qwen_req | ${=H} 'mkdir -p /root/sim/w && cd /root/sim/w && tar xf - && du -sh /root/sim/w && echo UP2_DONE'
