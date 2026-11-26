#!/bin/zsh
# chain1(人手のみ, pid $1)の完了を待って、人手+反転v15 の2本目を回す
# ★ rev_to_dpo の rglob はシンボリックリンクを辿らない(実測0本)ので、ハードリンクで束ねる
cd ~/dev/PARC2026_pre
while kill -0 "$1" 2>/dev/null; do sleep 120; done
echo "=== chain1 終了を確認 $(date '+%m/%d %H:%M') → chain2 開始 ==="
rm -rf work/pool_humanrev; mkdir -p work/pool_humanrev/human work/pool_humanrev/rev
for f in work/pool_human_replay/*.npz; do ln "$f" work/pool_humanrev/human/; done
for f in work/pool_t3_v15/*.npz; do ln "$f" work/pool_humanrev/rev/; done
for f in work/pool_t3_shelf_dev/*.npz; do [ -e "$f" ] && ln "$f" work/pool_humanrev/rev/; done   # 棚(黄色い本)の dev 採取分
for f in work/pool_t3_twomugs_dev/*.npz; do [ -e "$f" ] && ln "$f" work/pool_humanrev/rev/; done   # two mugs(2目標)の dev 採取分
./venv/bin/python work/fix_instr.py "work/pool_humanrev/rev/*.npz"   # 公式4タスクと同じソースは公式の指示文に
echo "束ね: human $(ls work/pool_humanrev/human | wc -l) / rev $(ls work/pool_humanrev/rev | wc -l)"
GATE_MAX=0.5 TAG=humanrev DATA=work/pool_humanrev STEPS=2000 zsh work/chain_pi_t3_human.sh
