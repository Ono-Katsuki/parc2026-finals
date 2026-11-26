cd /root/sim/pre/work || exit 1
[ -d t3sub_s6q_ft23b_yc ] && { echo "もうある"; exit 1; }
cp -R t3sub_s6q_ft23b t3sub_s6q_ft23b_yc
Y=/root/sim/pre/work/t3lite/yawd; cp $Y/yc_book1.pt t3sub_s6q_ft23b_yc/model_weights/yc_book.pt; cp $Y/yc_fp2.pt t3sub_s6q_ft23b_yc/model_weights/yc_fp.pt; cp $Y/yc_mk2.pt t3sub_s6q_ft23b_yc/model_weights/yc_mk.pt
/root/simenv/bin/python t3lite/yc_patch.py t3sub_s6q_ft23b_yc/policy_server.py
ls -la t3sub_s6q_ft23b_yc/model_weights | grep "yc_\|qwen" | cut -c1-140; diff <(cd t3sub_s6q_ft23b; md5sum model_weights/*.pt) <(cd t3sub_s6q_ft23b_yc; md5sum model_weights/*.pt)
cd /root/sim/pre; export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
for k in "book book" "mk moka" "fp frypan"; do set -- $k; /root/simenv/bin/python work/t3lite/yc_test.py work/t3sub_s6q_ft23b_yc work/t3lite/c7y_ho $1 $2 2>&1 | grep -v Warning | tail -n 3; done
