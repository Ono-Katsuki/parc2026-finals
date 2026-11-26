#!/bin/bash
set -e
FB=/tmp/fakebox; REPO=$(cd "$(dirname "$0")/../.." && pwd); REAL=$REPO/venv/bin/python
rm -rf $FB/home $FB/work $FB/push.log; mkdir -p $FB/bin $FB/fake; cp "$REPO"/work/fakebox/fake/*.py $FB/fake/; cp "$REPO"/work/fakebox/bin/* $FB/bin/; chmod +x $FB/bin/*; mkdir -p $FB/home/data/parc/stamps $FB/home/venv_parc/bin $FB/work
H=$FB/home; P=$H/data/parc; ROOT=$FB/work; KIT=$ROOT/kit
cat > $H/venv_parc/bin/python <<PYW
#!/bin/bash
case "\${1:-}" in
  */oft/train_oft_sft.py) shift; exec $REAL $FB/fake/fake_train.py "\$@";;
  */oft_gpu/soup_from_adapters.py) shift; exec $REAL $FB/fake/fake_soup.py "\$@";;
  */oft_gpu/oft_server_ab.py) shift; exec $REAL $FB/fake/fake_server.py "\$@";;
  */work/collect_dpo.py) shift; exec $REAL $FB/fake/fake_collect.py "\$@";;
  */oft_gpu/make_mix.py) shift; exec $REAL $FB/fake/fake_mix.py "\$@";;
  *) exec $REAL "\$@";;
esac
PYW
chmod +x $H/venv_parc/bin/python; touch $H/venv_parc/pins_v2
mkdir -p $KIT/oft $KIT/oft_gpu $KIT/work/evalcfg $KIT/finals_sub/vendor
cp $REPO/oft/train_oft_sft.py $KIT/oft/; cp $REPO/oft_gpu/*.sh $REPO/oft_gpu/*.py $KIT/oft_gpu/
cp $REPO/work/evalcfg/*.txt $REPO/work/evalcfg/tc.json $REPO/work/evalcfg/tc_l90.json $KIT/work/evalcfg/
cat > $KIT/oft_gpu/make_sub_zip.sh <<'ZIP'
#!/bin/bash
set -euo pipefail
SRC=$1; OUT=$2; T=$(mktemp -d); mkdir -p $T/model_weights/policy; cp $SRC/config.json $T/model_weights/policy/; cp $SRC/*_checkpoint.pt $T/model_weights/
(cd $T && zip -qr "$OUT" model_weights); rm -rf $T; echo "fake zip → $OUT"
ZIP
chmod +x $KIT/oft_gpu/*.sh
# 小さなマニフェスト: r2 のレッグが使う全プールに 1 ファイル
POOLS="pool_pi05 pool_oft pool_t2boost pool_hrep_lp pool_l90_replay pool_l90_replay_ol pool_mac_t12 pool_mac_t12_pi pool_fast_t12 pool_fast_struct pool_self_oft pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_ris pool_kick_background pool_rp_oft_objects pool_rp_pi_objects pool_mac_t12_rb pool_mac_t12_pi_rb pool_rp_oft_camera pool_rp_oft_noise pool_rp_pi_noise pool_l90_ris pool_hrep_ris pool_shift_l90 pool_shift_lp pool_hrep_ol"
$REAL - $KIT/work/evalcfg/r2_manifest.json $POOLS <<'PY'
import json, sys
out, pools = sys.argv[1], sys.argv[2:]
json.dump({"id": "fake00001", "created": "x", "repos": {"HF_DATA2_USER/parc2026-data2": {"revision": "r", "pools": {p: {"path": p, "n": 1, "bytes": 3, "files": {"f.npz": 3}} for p in pools}}}}, open(out, "w"))
PY
D=$P/pools_r2_fake00001; for p in $POOLS; do mkdir -p $D/$p; printf 'abc' > $D/$p/f.npz; done; echo fake00001 > $D/READY
LP=$ROOT/LIBERO-plus/libero/libero; mkdir -p $LP/bddl_files/libero_90x; touch $LP/__init__.py; for i in $(seq 1 263); do mkdir -p $LP/assets/scenes/s$i; done
mkdir -p $ROOT/finrepo $ROOT/oft_model; echo '#!/bin/bash' > $ROOT/finrepo/evaluate.sh; echo '{}' > $ROOT/oft_model/config.json
for s in s01_kit s01_lp s01_fin s02 s03 s15; do touch $P/stamps/$s; done; echo "BATCH=4 ACCUM=4" > $P/bench.txt; touch $ROOT/.parc_pulled
echo tok > $P/.hf_token_data; echo tok > $P/.hf_token_data2
echo "setup ok"
