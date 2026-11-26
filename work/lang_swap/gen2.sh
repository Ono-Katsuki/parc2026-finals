#!/bin/zsh
# 10/02 17:00 籠の手本を増やす(ユーザーの指示): 別の変種 16 個/場面 × 4 種類 × 6 本、置き場所の入れ替えは物自身のデモを曲げて追う(warp)。
#   1 本目は今から(グループ A → B)、2 本目は R1 のログの注釈が終わってから(グループ C)。出力は同じ work/pool_lang_swap(既にある変種は飛ばす)
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PYTHONUNBUFFERED=1
echo $$ > work/lang_swap/gen2.pid
g() { ./venv/bin/python work/lang_swap/swap_replay.py --only "$1" --variants 16 --per-variant 6 --seed 4 --pos-method warp \
        --exclude work/lang_swap/exclude_ids.txt --out work/pool_lang_swap --workdir /tmp/lang_swap2_wd_$2 > work/logs/lang_gen2_$2.log 2>&1
      say "グループ $2: $(grep LANG_SWAP_DONE work/logs/lang_gen2_$2.log | cut -c1-150)"; }
( g "alphabet_soup|bbq_sauce|butter" A; g "chocolate_pudding|cream_cheese|ketchup|milk" B ) &
( while pgrep -f "work/annotate_replay.py" > /dev/null; do sleep 60; done; say "注釈が終わった → グループ C を開始"; g "orange_juice|salad_dressing|tomato_sauce" C ) &
wait
say "籠の手本の追加 終了: $(ls work/pool_lang_swap/*.npz | wc -l | tr -d ' ') ファイル"
