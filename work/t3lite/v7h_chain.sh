#!/bin/zsh
# ★ 11/21 置く側の旗(v7np)で付け直したラベルから頭を作り、提出の形に差して対で測る(測定専用の写し。zip にしない)。
#   1. 付け直しの終わり(v7h/relabel.log の V7H_RELABEL_DONE)を待つ
#   2. Mac のロックを取って、head_f3 と同じ作り方(fxtrain.py・head_c2 から 12,000 step・乱数 0・什器の束も同じ)で、--old だけ付け直した束にした head_f3n を作る
#      → 対照は今の head_f3(= 提出の head_d3 の動きの網と同じ)。違うのはラベルの 3〜5% のコマだけ。36,000 step の版 head_f3n36 も作る(ラベルへ動き切らないとき用)
#   3. lab_shift.py で、変わったコマで頭が新しいラベルへどれだけ動いたかを出す
#   4. 測定専用の写し work/t3sub_kzs15_hn(kzs15s の頭だけ head_f3n)・work/t3sub_kzp_hn(kzps の頭だけ head_f3n)を作る → ロックを放す
#   5. zf2.sh hn15 "" "c951 ccl" work/t3sub_kzs15_hn(相手: kzs15s_c951 46/60・kzs15s_ccl 53/60、kzps 46・55)
#   印 V7H_CHAIN_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; V=$S/v7h; L=work/t2eval/.mac_busy; PY=./venv/bin/python
die() { echo "★ $1"; exit 1; }
until grep -q V7H_RELABEL_DONE $V/relabel.log 2>/dev/null; do grep -q '★' $V/relabel.log 2>/dev/null && die "付け直しが失敗"; sleep 10; done
[ -e $V/head_f3n.pt ] && die "head_f3n.pt がもうある"
for d in work/t3sub_kzs15_hn work/t3sub_kzp_hn; do [ -e $d ] && die "写しがもうある $d"; done
until ( set -o noclobber; echo "v7h $$" > $L ) 2>/dev/null; do sleep 3; done; trap "rm -f $L" EXIT
echo "$(date +%H:%M) ロックを取った"
OLD=$V/old_rl,$V/old_rlu,$V/rlp,$V/old_rl2,$V/old_rlu2,$V/old_r1,$V/old_u1,$V/old_r2,$V/old_u2
BK=""; for i in 1 2 3 4 5; do for b in c1 o1 s1 d1 c2 o2 s2 d2; do BK="$BK,$V/$b"; done; done
FX=$S/fxd/t1,$S/fxd/t2,$S/fxd/dg1,$S/fxd/dg2
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
$PY $S/fxtrain.py --base $S/mini27/head_c2.pt --old "$OLD$BK" --fx $FX --head $V/head_f3n.pt --steps 12000 > $V/head_f3n.log 2>&1 || die "fxtrain 12k が失敗"
grep -q FXTRAIN_DONE $V/head_f3n.log || die "head_f3n が出来ず"; grep -a "コマ\|終わり" $V/head_f3n.log | head -1 | cut -c1-200; grep -a "終わり" $V/head_f3n.log
$PY $S/fxtrain.py --base $S/mini27/head_c2.pt --old "$OLD$BK" --fx $FX --head $V/head_f3n36.pt --steps 36000 > $V/head_f3n36.log 2>&1 || die "fxtrain 36k が失敗"
grep -q FXTRAIN_DONE $V/head_f3n36.log || die "head_f3n36 が出来ず"; grep -a "終わり" $V/head_f3n36.log
D=$S/mini27
$PY $S/lab_shift.py $V $D/old_rl,$D/old_rlu,$S/mini25/rlp,$D/old_rl2,$D/old_rlu2,$D/old_r1,$D/old_u1,$D/old_r2,$D/old_u2 150 f3=$S/fxh/head_f3.pt f3n=$V/head_f3n.pt f3n36=$V/head_f3n36.pt 2>&1 | tee $V/lab_shift.txt | cut -c1-300
grep -q LAB_SHIFT_DONE $V/lab_shift.txt || die "lab_shift が失敗"
for pr in "kzs15s kzs15_hn" "kzps kzp_hn"; do
  a=work/t3sub_${pr% *}; b=work/t3sub_${pr#* }; mkdir -p $b/model_weights; cp $a/policy_server.py $a/requirements.txt $b/
  for f in $a/model_weights/*; do n=${f:t}; if [ $n = head.pt ]; then ln -s $PWD/$V/head_f3n.pt $b/model_weights/head.pt; else ln -s "$(readlink $f)" $b/model_weights/$n; fi; done
  [ "$(ls $a/model_weights | wc -l)" = "$(ls $b/model_weights | wc -l)" ] || die "写しの重みの数が合わない $b"
  cmp -s $a/policy_server.py $b/policy_server.py || die "サーバが違う $b"
done
rm -f $L; trap - EXIT; echo "$(date +%H:%M) 頭と写しが出来た → 対の測定へ"
$S/zf2.sh hn15 "" "c951 ccl" work/t3sub_kzs15_hn
echo "$(date +%H:%M) V7H_CHAIN_DONE"
