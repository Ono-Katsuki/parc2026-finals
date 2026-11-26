#!/bin/zsh
# ★ 11/17 採点の項の測定(ユーザーの指示): T2 r3t2m4 41k の素 + 速さ 1.15 倍(PARC_SPD 既定 1.15・平均化なし)を LB へ。
#   比べる相手は素の 0.708。step −6%・jerk +34%(手元 30 課題 25 対 25)。上がれば時間の項が効いている。d9i が終わってから(ディスクとメモリ)。
set -uo pipefail
cd ~/dev/PARC2026_pre; D=work/t2eval/pte; PY=./venv/bin/python; export HF_HUB_DISABLE_XET=1; L=work/t2eval/.mac_busy
for n in $(seq 1 720); do grep -aq D9I_DONE work/t3lite/e2eq_d9i.out 2>/dev/null && break; sleep 30; done
grep -aq D9I_DONE work/t3lite/e2eq_d9i.out || { echo "★ d9i が終わらない"; exit 1; }
until ( set -o noclobber; echo "t2probe $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
f=$(df -g / | tail -1 | awk '{print $4}'); echo "$(date '+%H:%M') 空き ${f}GB"; [ "$f" -ge 13 ] || { echo "★ 空きが足りない"; exit 1; }
U="$HOME/Library/Mobile Documents/com~apple~CloudDocs/Park2026/upload.nosync"; Z="$U/sub_t2_r3t2m4c41000_s115.zip"
$PY $D/hf_get.py pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip "$Z" || { echo "★ DL 失敗"; exit 1; }
s=$(shasum -a 256 "$Z" | cut -c1-8); echo "重み照合 $s"; [ "$s" = 4e83c9ee ] || { echo "★ sha 不一致"; exit 1; }
$PY $D/swap_server.py "$Z" $D/srv_s115/policy_server.py || exit 1
$PY validate_submission.py "$Z" --static 2>&1 | tail -4 | cut -c1-200
$PY - "$Z" <<'P' || exit 1
import sys,zipfile
z=zipfile.ZipFile(sys.argv[1]); print('testzip',z.testzip(),'本数',len(z.infolist()))
s=z.read('policy_server.py').decode(); assert 'PARC_TE", "0"' in s and 'PARC_SPD", "1.15"' in s and 'PARC_GOLDEN", "0"' in s and '[AUTOFIX] 正面' not in s; print('既定 OK')
P
shasum -a 256 "$Z"; ls -l "$Z" | cut -c25-; echo T2PROBE_DONE
