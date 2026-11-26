#!/bin/zsh
# 10/28 R3 T3 格子の空きマス(records/2026-10-28/t3_grid_coverage.md)の手本。★ Mac の sim はユーザーの許可で 20:00 から。
#   課題 = work/gen_t3_grid.py → work/t3_grid(523 課題、BENCH.json・MANIFEST.tsv)、優先順 work/evalcfg/t3_grid_p1.txt
#   初期状態 = work/make_init_grid.py(LIBERO の bddl サンプラが init 述語どおりに置く → 公式の注入手順で検証)。
#     ★ make_init_synth は使わない: 借りた土台では X を置き場へ動かさず、棚/引き出し/caddy の高さも合わない(make_init_grid.py の冒頭)
#   先生 = teacher_x(r3_gen_1020.sh と同じ環境変数: TX_XSCENE=1・TX_BLACK_REDRAW=6、--vis --vis-force)
#   ★ init の無い課題は先生に渡さない: A/E は init が無いと順方向の終わりの状態(X が from に無い)で始めてしまう
#   PASS=1(既定): 優先 1〜3(家へ戻す・別の什器・新しい組み合わせ、301 課題)を 1 課題 3 本 → work/pool_t3g1028_p1
#   PASS=2: 1 巡目で成功した課題に init を 7 本足して(別の種・別の dir)計 10 本へ → work/pool_t3g1028_p2
#   PASS=3: 優先 4・5(引き出しから出す 190・STUDY4 の本と棚 32)を 3 本 → work/pool_t3g1028_p3
#   起動: nohup zsh work/r3_gen_grid.sh > work/logs/r3_gen_grid_p1.out 2>&1 &     (PASS=2 / PASS=3 は前の巡が終わってから)
#   ★ 10/28 20:10 幅優先に変更: 先生は 1 回 150〜190 秒(--vis で毎フレーム変種を描く)で 1 巡目 903 回は約 15h。
#     課題ごとに 3 回続けると途中で止めたとき手付かずの課題が残るので、init 1 本目だけで全課題(掃引 a → <OUT>a)
#     → 残りの init で全課題(掃引 b → <OUT>b)。init は全本数を作ってから <INIT>_s0 / <INIT>_s1 に切り分ける
#   ★ 10/28 20:45 SWEEPS=a だけ / b だけも可(PASS=3 は a で歩留まりを見てから b)。make_init_grid に --scan(電子レンジの中・棚の段は
#     LIBERO の In 配置器が天井に食い込ませる → 外れたときだけ高さを探して置き直す)。1 巡目で直した 14 課題は work/pool_t3g1028_p1c
#     (先生は 12 回 0 成功で止めた)。--borrow(caddy の仕切りの本は人手デモの終わりの姿勢を caddy 座標で写す)の 20 課題は work/pool_t3g1028_p1d
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 TX_BLACK_REDRAW=6 MAGICK_HOME=/opt/homebrew
PASS=${PASS:-1}; NSH=${NSH:-3}; SWEEPS=${SWEEPS:-a b}
PL=work/evalcfg/t3_grid_p1.txt
W=work/t3g1028; mkdir -p $W work/logs
NFILE=""
case $PASS in
  1) PRIO="1 2 3"; INIT=work/t3_grid_init;    NI=3; SEED=0; OUT=work/pool_t3g1028_p1;;
  2) PRIO="";      INIT=work/t3_grid_init_p2; NI=7; SEED=1; OUT=work/pool_t3g1028_p2;;
  3) PRIO="4 5";   INIT=work/t3_grid_init;    NI=3; SEED=0; OUT=work/pool_t3g1028_p3;;
  # ★ 10/31 PASS=4: 手本 0 本のマスの取り直し(records/2026-10-30/r3x.md)。これまでの init は全部 --seed 0 で、2 回目の p3 は同じ init だった
  #   → 別の種(4)で init を作り直し、1 課題 3 本。一覧 work/evalcfg/t3_grid_p4.txt(引き出しの小物・ST4 の棚・接触が主・関節は除く)
  4) PRIO="";      INIT=work/t3_grid_init_p4; NI=3; SEED=4; OUT=work/pool_t3g1031_p4;;
  # ★ 11/01 PASS=6: 深さ(ユーザーの指示)。手本のあるマスに新しい init(種 6)で 1 課題 12 本。
  #   一覧 work/evalcfg/t3_grid_depth_mac.txt(深さの 265 課題の 1/4、残りは box の r3_gen_grid_box.sh TAG=d6)
  6) PRIO="";      INIT=work/t3_grid_init_d6m; NI=12; SEED=6; OUT=work/pool_t3g1101_d6m;;
  # ★ 11/01 PASS=7: PASS=6 の後でまだ 15 本に足りない 36 課題。init の本数は課題ごと(当たり率の低い課題ほど多く・上限 40、
  #   work/evalcfg/t3_grid_depth_mac7.tsv → make_init_grid --n-file)。掃引 b は本数の多い課題から空いているシャードへ(名前順だと偏る)
  7) PRIO="";      INIT=work/t3_grid_init_d7m; NI=40; SEED=7; OUT=work/pool_t3g1101_d7m; NFILE=work/evalcfg/t3_grid_depth_mac7.tsv;;
  *) echo "PASS は 1/2/3/4/6/7"; exit 1;;
esac
echo "$(date '+%m/%d %H:%M') 格子 PASS=$PASS 開始(シャード $NSH、init $NI 本/課題)"
# 課題の一覧
if [ $PASS = 4 ]; then
  cp work/evalcfg/t3_grid_p4.txt $W/list_p$PASS.txt
elif [ $PASS = 6 ]; then
  cp work/evalcfg/t3_grid_depth_mac.txt $W/list_p$PASS.txt
elif [ -n "$NFILE" ]; then
  grep -v '^#' $NFILE | cut -f1 | grep . > $W/list_p$PASS.txt
elif [ $PASS = 2 ]; then
  # 1 巡目で 1 本以上成功した課題
  python3 -I -c "
import glob
ok = sorted({f.split('/')[-1].rsplit('__i', 1)[0] for f in glob.glob('work/pool_t3g1028_p1[abcd]/*.npz')})
print('\n'.join(ok))" > $W/list_p$PASS.txt
else
  python3 -I - $PL "$PRIO" > $W/list_p$PASS.txt <<'PY'
import sys
want = set(sys.argv[2].split()); cur = None
for ln in open(sys.argv[1]):
    ln = ln.strip()
    if ln.startswith("# --- "):
        cur = ln.split()[2]
    elif ln and not ln.startswith("#") and cur in want:
        print(ln)
PY
fi
NT=$(grep -c . $W/list_p$PASS.txt)
echo "  課題 $NT"
[ "$NT" -gt 0 ] || { echo "課題が無い"; exit 1; }
# 1) 初期状態(シャードごとに並列)
NARGS=(); [ -n "$NFILE" ] && NARGS=(--n-file $NFILE)
for i in $(seq 0 $((NSH - 1))); do
  awk -v i=$i -v n=$NSH '(NR - 1) % n == i' $W/list_p$PASS.txt > $W/init_p${PASS}_$i.txt
  nice -n 5 ./venv/bin/python work/make_init_grid.py --tasks-file $W/init_p${PASS}_$i.txt --out $INIT --n $NI --tries ${TRIES:-30} --seed $SEED --only-missing --scan --borrow $NARGS \
    > work/logs/t3g1028_init_p${PASS}_$i.log 2>&1 &
done
wait
NAMES_FILE=$W/teach_p$PASS.txt
python3 -I - $W/list_p$PASS.txt $INIT > $NAMES_FILE <<'PY'
import sys
from pathlib import Path
for n in (l.strip() for l in open(sys.argv[1]) if l.strip()):
    if (Path(sys.argv[2]) / f"{n}.pruned_init").exists():
        print(n)
PY
NI_OK=$(grep -c . $NAMES_FILE)
echo "$(date '+%m/%d %H:%M') 初期状態 $NI_OK / $NT 課題(ログ work/logs/t3g1028_init_p${PASS}_*.log)"
[ "$NI_OK" -gt 0 ] || { echo "init が 1 つも無い"; exit 1; }
ONLY=$(paste -sd'|' $NAMES_FILE)
# 1.5) init を 1 本目(掃引 a)と残り(掃引 b)に切り分ける
./venv/bin/python -I - $NAMES_FILE $INIT <<'PY'
import sys, torch, numpy as np
from pathlib import Path
src = Path(sys.argv[2]); a = Path(f"{src}_s0"); b = Path(f"{src}_s1"); a.mkdir(exist_ok=True); b.mkdir(exist_ok=True)
na = nb = 0
for n in (l.strip() for l in open(sys.argv[1]) if l.strip()):
    x = np.asarray(torch.load(src / f"{n}.pruned_init", weights_only=False))
    torch.save(x[:1], a / f"{n}.pruned_init"); na += 1
    if len(x) > 1:
        torch.save(x[1:], b / f"{n}.pruned_init"); nb += 1
print(f"  掃引 a {na} 課題 / 掃引 b {nb} 課題")
PY
# 2) 先生 x(--shard i/NSH は init のある課題を名前順に割る)。掃引 a = init 1 本目で全課題 → 掃引 b = 残りの init
for SW in ${=SWEEPS}; do
  if [ $SW = a ]; then SINIT=${INIT}_s0; SNI=1; SOFF=0; else SINIT=${INIT}_s1; SNI=$((NI - 1)); SOFF=50; fi
  # ★ 掃引ごとに init のある課題だけ(init が 1 本しか取れなかった課題を b に渡すと A/E は順方向の終わりの状態で始めてしまう)
  SONLY=$(grep -xFf <(ls $SINIT | sed 's/\.pruned_init$//') $NAMES_FILE | paste -sd'|' -)
  [ -n "$SONLY" ] || { echo "  掃引 $SW は課題が無い"; continue; }
  echo "$(date '+%m/%d %H:%M') 掃引 $SW 開始(init $SNI 本/課題・$(echo $SONLY | tr '|' '\n' | grep -c .) 課題 → ${OUT}$SW)"
  # ★ 11/01 課題ごとの本数(NFILE)の掃引 b: 本数の多い課題から、いま一番軽いシャードへ詰める(--shard i/NSH の名前順だと偏る)
  SHF=$W/shards_p${PASS}${SW}.txt; rm -f $SHF
  if [ $SW = b ] && [ -n "$NFILE" ]; then
    ./venv/bin/python -I - $SINIT $NSH "$SONLY" > $SHF <<'PY'
import sys, torch, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); k = int(sys.argv[2]); want = set(sys.argv[3].split("|"))
w = sorted(((len(np.asarray(torch.load(p, weights_only=False))), p.name[: -len(".pruned_init")]) for p in d.glob("*.pruned_init")
            if p.name[: -len(".pruned_init")] in want), reverse=True)
bins = [[0, []] for _ in range(k)]
for n, t in w:
    b = min(bins, key=lambda x: x[0]); b[0] += n; b[1].append(t)
for s, ts in bins:
    print(s, "|".join(ts))
PY
    echo "  シャードの init 本数 $(cut -d' ' -f1 $SHF | paste -sd' ' -)"
  fi
  for i in $(seq 0 $((NSH - 1))); do
    if [ -s $SHF ]; then SO=$(sed -n "$((i + 1))p" $SHF | cut -d' ' -f2); SH=0/1; else SO=$SONLY; SH=$i/$NSH; fi
    [ -n "$SO" ] || continue
    nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_grid --exclude-bench /nonexistent --mech "A|D|E" --only "$SO" \
      --inits $SNI --vis --vis-force --init-dir $SINIT --seed $((6100 + 10 * PASS + SOFF + i)) --shard $SH --out ${OUT}$SW \
      > work/logs/t3g1028_tx_p${PASS}${SW}_$i.log 2>&1 &
  done
  wait
  echo "$(date '+%m/%d %H:%M') 掃引 $SW 終わり 手本 $(ls ${OUT}$SW/*.npz 2>/dev/null | wc -l | tr -d ' ') 本"
done
python3 -I - ${OUT}a ${OUT}b <<'PY'
import json, glob, sys
from collections import Counter
rs = [r for d in sys.argv[1:] for f in glob.glob(d + "/summary_*.json") for r in json.load(open(f))]
ok = [r for r in rs if r["ok"]]
why = Counter(r["why"][:14] for r in rs if not r["ok"])
print(f"  試行 {len(rs)}・成功 {len(ok)}・成功した課題 {len({r['task'] for r in ok})} / {len({r['task'] for r in rs})}")
print("  失敗の内訳", dict(why.most_common(8)))
print("  型別の成功", dict(Counter(r["task"][0] for r in ok)))
PY
echo "$(date '+%m/%d %H:%M') GRID_P${PASS}_DONE 手本 $(print -l ${OUT}a/*.npz(N) ${OUT}b/*.npz(N) | grep -c .) 本 → ${OUT}a ${OUT}b"
