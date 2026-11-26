#!/bin/zsh
# ★ 11/19 T3 LB 用 zip(s6 = 名前の表なし + 視点の網 cam_net6、聞き直し qwen_req は入れない)。$1 = 種類の網(kind5.pt / kind6.pt)。
#   測定用の T3_KLOG 行は抜く。CAMNET は既定 True(採点環境は環境変数を渡さない)。印 T3S6_ZIP_DONE
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
K=${1:?種類の網}; S=work/t3sub_s6z; Z=work/t3sub_s6z.zip
[ -e $S ] || [ -e $Z ] && { echo "★ 既にある"; exit 1; }; [ -f $K ] || { echo "★ 網が無い"; exit 1; }
mkdir -p $S/model_weights
cp work/t3sub_s6/requirements.txt $S/
grep -v T3_KLOG work/t3sub_s6/policy_server.py | sed 's/^    CAMNET = False /    CAMNET = True  /' > $S/policy_server.py
grep -q '^    CAMNET = True' $S/policy_server.py || { echo "★ CAMNET の書き換え失敗"; exit 1; }
grep -q 'T3_GLOG\|T3_SLOG\|T3_GFIX\|T3_CAMLOG' $S/policy_server.py && { echo "★ 測定用の行が残っている"; exit 1; }
for f in work/t3sub_s6/model_weights/*; do n=${f:t}; [ $n = qwen_req ] && continue; [ $n = kind.pt ] && continue; ln -s ${f:A} $S/model_weights/$n; done
ln -s ${K:A} $S/model_weights/kind.pt
[ -e $S/model_weights/qwen_req ] && { echo "★ qwen_req が入っている"; exit 1; }
grep -rl "/Users/" $S/policy_server.py $S/model_weights/*/config.json $S/model_weights/*.json 2>/dev/null && { echo "★ ユーザー名入りパス"; exit 1; }
( cd $S && zip -qr ../t3sub_s6z.zip . ) || { echo "★ zip 失敗"; exit 1; }
./venv/bin/python validate_submission.py --static $Z 2>&1 | tail -3
unzip -l $Z | tail -1; ls -l $Z | awk '{print $5}'; shasum -a 256 $Z | cut -c1-64
echo "T3S6_ZIP_DONE"
