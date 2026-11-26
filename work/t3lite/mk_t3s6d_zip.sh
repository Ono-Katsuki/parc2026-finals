#!/bin/zsh
# ★ 11/20 T3 LB 用 zip(s6d = 提出した s6z + 頭の「終わり」の出力 head_d3 + 聞き直し qwen_req。学習した done の出力で次へ進み、次の物と置き場は学習した Qwen が画面から答える)。
#   測定用の T3_DBG 行は抜く。CAMNET は既定 True(採点環境は環境変数を渡さない)。印 T3S6D_ZIP_DONE
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
S0=work/t3sub_s6d; S=work/t3sub_s6dz; Z=work/t3sub_s6dz.zip
[ -e $S ] || [ -e $Z ] && { echo "★ 既にある"; exit 1; }
mkdir -p $S/model_weights
cp $S0/requirements.txt $S/
grep -v "T3_DBG" $S0/policy_server.py > $S/policy_server.py
grep -q '^    CAMNET = True' $S/policy_server.py || { echo "★ CAMNET が既定 True でない"; exit 1; }
grep -q 'T3_GLOG\|T3_SLOG\|T3_GFIX\|T3_CAMLOG\|T3_KLOG\|T3_DBG\|self\.rel\b' $S/policy_server.py && { echo "★ 測定用の行か古い引き金が残っている"; exit 1; }
grep -q 'self.dfire and self.prior is not None' $S/policy_server.py || { echo "★ 学んだ終わりの引き金が無い"; exit 1; }
./venv/bin/python -c "compile(open('$S/policy_server.py').read(),'ps','exec')" || { echo "★ compile 失敗"; exit 1; }
for f in $S0/model_weights/*; do ln -s ${f:A} $S/model_weights/${f:t}; done
[ -d $S/model_weights/qwen_req/. ] || { echo "★ qwen_req が無い"; exit 1; }
./venv/bin/python -c "
import torch; K=torch.load('$S/model_weights/head.pt',weights_only=False,map_location='cpu'); assert 'dnet' in K, '終わりの枝が無い'; print('head: d_in',K['d_in'],'hidden',K['hidden'],'done',K.get('done'))" || exit 1
grep -rl "/Users/" $S/policy_server.py $S/model_weights/*/config.json $S/model_weights/*.json 2>/dev/null && { echo "★ ユーザー名入りパス"; exit 1; }
( cd $S && zip -qr ../t3sub_s6dz.zip . ) || { echo "★ zip 失敗"; exit 1; }
./venv/bin/python validate_submission.py --static $Z 2>&1 | tail -3
unzip -l $Z | tail -1; ls -l $Z | awk '{print $5}'; shasum -a 256 $Z | cut -c1-64
echo "T3S6D_ZIP_DONE"
