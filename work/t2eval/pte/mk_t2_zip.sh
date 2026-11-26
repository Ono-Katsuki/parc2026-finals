#!/bin/zsh
# ★ 11/06 T2 の平均化 zip: HF r3t2m4 41k zip(4e83c9ee)→ サーバだけ差し替え。
set -e
cd ~/dev/PARC2026_pre; D=work/t2eval/pte; PY=./venv/bin/python; export HF_HUB_DISABLE_XET=1
U="$HOME/Library/Mobile Documents/com~apple~CloudDocs/Park2026/upload.nosync"; Z="$U/sub_t2_r3t2m4c41000_te10.zip"
$PY $D/hf_get.py pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip "$Z"
s=$(shasum -a 256 "$Z" | cut -c1-8); echo "重み照合 $s"; [ "$s" = 4e83c9ee ] || { echo "★ sha 不一致"; exit 1; }
$PY $D/swap_server.py "$Z" $D/srv_sub/policy_server.py
$PY validate_submission.py "$Z" --static 2>&1 | tail -4 | cut -c1-200
$PY - "$Z" <<'P'
import sys,zipfile
z=zipfile.ZipFile(sys.argv[1]); print('testzip',z.testzip(),'本数',len(z.infolist()))
s=z.read('policy_server.py').decode(); assert 'PARC_TE", "10"' in s and 'PARC_GOLDEN", "0"' in s and '[AUTOFIX] 正面' not in s; print('既定 OK')
P
shasum -a 256 "$Z"; ls -l "$Z" | cut -c25-; echo T2ZIP_DONE
