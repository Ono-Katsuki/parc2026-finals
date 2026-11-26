#!/bin/zsh
# ★ 11/05 T1 の平均化 zip: HF r3t1ms zip(73f0344e)+ expert_14000 → f5f826df(LB 0.609 と同じ重み)→ サーバだけ差し替え。
set -e
cd ~/dev/PARC2026_pre; D=work/t2eval/pte; PY=./venv/bin/python; export HF_HUB_DISABLE_XET=1
U="$HOME/Library/Mobile Documents/com~apple~CloudDocs/Park2026/upload.nosync"; Z="$U/sub_t1_r3t1ms4c14000_te10.zip"
$PY $D/hf_get.py pi/r3/r3t1ms4p/expert_14000 $D/exp14k
$PY $D/hf_get.py pi/r3/r3t1ms/sub_t1_r3t1msc14000_G.zip "$Z"
shasum -a 256 "$Z" | cut -c1-16
$PY work/t2eval/patch_expert_zip.py "$Z" $D/exp14k 2>&1 | grep -v Warn | tail -2 | cut -c1-200
rm -rf $D/exp14k
s=$(shasum -a 256 "$Z" | cut -c1-64); echo "重み照合 $s"; [ "$s" = f5f826df5eda11bdf3ffd36ef25a00e0f6812cf685ddbd008106ddea20b60647 ] || { echo "★ sha 不一致"; exit 1; }
$PY $D/swap_server.py "$Z" $D/srv_sub/policy_server.py
$PY validate_submission.py "$Z" --static 2>&1 | tail -4 | cut -c1-200 || true
$PY - "$Z" <<'P'
import sys,zipfile
z=zipfile.ZipFile(sys.argv[1]); print('testzip',z.testzip(),'本数',len(z.infolist()))
s=z.read('policy_server.py').decode(); assert 'PARC_TE", "10"' in s and 'PARC_GOLDEN", "0"' in s and '[AUTOFIX] 正面' not in s; print('既定 OK')
P
shasum -a 256 "$Z"; ls -l "$Z" | cut -c25-; echo T1ZIP_DONE
