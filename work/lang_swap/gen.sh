#!/bin/zsh
# 10/02 籠の 4 種類の手本(元のまま / 指示の差し替え / 置き場所の入れ替え 2 つ)を 3 本並列で作る。出力 work/pool_lang_swap、ログ work/logs/lang_gen_*.log
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PYTHONUNBUFFERED=1
echo $$ > work/lang_swap/gen.pid
i=0
for grp in "alphabet_soup|bbq_sauce|butter|chocolate_pudding" "cream_cheese|ketchup|milk" "orange_juice|salad_dressing|tomato_sauce"; do
  i=$((i + 1))
  ./venv/bin/python work/lang_swap/swap_replay.py --only "$grp" --variants 8 --per-variant 6 --seed 2 \
      --exclude work/lang_swap/exclude_ids.txt --out work/pool_lang_swap --workdir /tmp/lang_swap_wd_$i > work/logs/lang_gen_$i.log 2>&1 &
done
wait
grep -h "LANG_SWAP_DONE" work/logs/lang_gen_*.log
