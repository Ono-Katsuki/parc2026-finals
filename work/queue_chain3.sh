#!/bin/zsh
# chain2(人手+反転)の完了を待って、反転データだけ(v15+棚+two mugs)で chain3
cd ~/dev/PARC2026_pre
while pgrep -f "queue_chain2.sh|chain_pi_t3_human.sh" > /dev/null; do sleep 120; done
echo "=== chain2 終了を確認 $(date '+%m/%d %H:%M') → chain3(反転のみ) 開始 ==="
rm -rf work/pool_revonly; mkdir -p work/pool_revonly/rev
for f in work/pool_t3_v15/*.npz work/pool_t3_shelf_dev/*.npz work/pool_t3_twomugs_dev/*.npz; do [ -e "$f" ] && ln "$f" work/pool_revonly/rev/; done
./venv/bin/python work/fix_instr.py "work/pool_revonly/rev/*.npz"
echo "束ね: rev $(ls work/pool_revonly/rev | wc -l)"
GATE_MAX=0.5 TAG=revonly DATA=work/pool_revonly STEPS=2000 zsh work/chain_pi_t3_human.sh
