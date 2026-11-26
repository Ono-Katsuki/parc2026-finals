#!/bin/zsh
# ★ 11/21 作り直した手本のレグ(r3t1rt)の expert を、T1 の提出 zip に入れる。mk_t1_zip.sh と同じ流れ(HF の r3t1ms zip 73f0344e の expert だけをその場で書き換える)。
#   サーバは 2 通り: plain = 元の zip のサーバのまま(LB 0.609 の版と同じ・比べの相手) / te10 = 平均化のサーバ(srv_sub)へ差し替え(LB 0.611 の版と同じ)。
#   expert は Pod が上げた HF katsukiono/parc2026-box:runs/pod1120/r3t1rtp/expert_<step>(無ければ HF_MODELS_USER の同じ道)。
#   空きは 11GB 要る(zip 9.1GB + expert)。足りなければ何もしないで止まる。
#   usage: mk_t1rt_zip.sh <step 例 14000> <plain|te10>   印 T1RTZIP_DONE
set -e
cd ~/dev/PARC2026_pre; D=work/t2eval/pte; PY=./venv/bin/python; export HF_HUB_DISABLE_XET=1
N=$1; F=$2
[ "$F" = plain ] || [ "$F" = te10 ] || { echo "★ 形は plain か te10"; exit 1; }
U="$HOME/Library/Mobile Documents/com~apple~CloudDocs/Park2026/upload.nosync"; Z="$U/sub_t1_r3t1rtc${N}_$F.zip"; X=$D/exp_rt$N
[ -e "$Z" ] && { echo "★ $Z が既にある"; exit 1; }
g=$(df -g / | tail -1 | awk '{print $4}'); [ "$g" -ge 11 ] || { echo "★ 空き ${g}GB(11GB 要る)"; exit 1; }
$PY $D/hf_get2.py katsukiono/parc2026-box main runs/pod1120/r3t1rtp/expert_$N $X || $PY $D/hf_get2.py HF_MODELS_USER/parc2026-models models runs/pod1120/r3t1rtp/expert_$N $X
ls $X | tr '\n' ' '; echo
$PY $D/hf_get.py pi/r3/r3t1ms/sub_t1_r3t1msc14000_G.zip "$Z"
s=$(shasum -a 256 "$Z" | cut -c1-8); echo "元の zip $s"; [ "$s" = 73f0344e ] || { echo "★ 元の zip の sha 不一致"; exit 1; }
$PY work/t2eval/patch_expert_zip.py "$Z" $X 2>&1 | grep -v Warn | tail -2 | cut -c1-200
[ "$F" = te10 ] && $PY $D/swap_server.py "$Z" $D/srv_sub/policy_server.py
$PY validate_submission.py "$Z" --static 2>&1 | tail -4 | cut -c1-200 || true
$PY - "$Z" "$F" <<'P'
import sys,zipfile
z=zipfile.ZipFile(sys.argv[1]); print('testzip',z.testzip(),'本数',len(z.infolist()))
s=z.read('policy_server.py').decode()
if sys.argv[2]=='te10': assert 'PARC_TE", "10"' in s and 'PARC_GOLDEN", "0"' in s and '[AUTOFIX] 正面' not in s; print('既定 OK(平均化)')
P
shasum -a 256 "$Z"; ls -l "$Z" | cut -c25-; echo "T1RTZIP_DONE $Z(expert の置き場 $X は zip のハッシュを記録してから消す)"
