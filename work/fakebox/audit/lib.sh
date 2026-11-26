# 監査用の道具(偽の box)。source して使う(09/30 点検 4 回目の 3 本目が作った。work/fakebox/README.md)
AUD=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FB=/tmp/fakebox; VPY=/Users/USER/dev/PARC2026_pre/venv/bin/python
mkdir -p $FB/audit   # ログ・pgids の置き場
export PARC_DATA_S3=s3://fakebox-dummy/parc PARC_DATA_REGION=us-east-1   # ★ 本物の S3 を指さない(Mac に aws は無いが念のため)
export HOME=$FB/home ROOT=$FB/work PATH=$FB/bin:$PATH HF_PAYLOAD=fake/repo
# lane <ログ名> [ENV=...]... : 新しいセッション(プロセスグループ)で box_chain.sh を背景起動。PGID を $FB/audit/pgids に残す
lane() {
  local log=$1; shift
  ( cd $FB/work && exec $VPY -c 'import os,sys; os.setsid(); os.execvp("env", ["env"]+sys.argv[1:])' "$@" bash $FB/work/kit/oft_gpu/box_chain.sh > $FB/audit/$log 2>&1 ) &
  local pid=$!; echo $pid >> $FB/audit/pgids; echo "$log pgid=$pid"
}
# killall_fake: インスタンスの死(全プロセス)
killall_fake() {
  for pg in $(cat $FB/audit/pgids 2>/dev/null); do kill -9 -- -$pg 2>/dev/null; done; : > $FB/audit/pgids
  /bin/sleep 0.5
}
# newinst: /work は kit だけ残して消す(.parc_pulled も消える)、~/data は空(S3 は残る)
newinst() {
  killall_fake
  find $FB/work -mindepth 1 -maxdepth 1 ! -name kit -exec rm -rf {} +
  rm -rf $FB/home/data; mkdir -p $FB/home/data; rm -rf $FB/s3_staging_*
  echo "== 新しいインスタンス($(date +%T))"
}
# waitfor <秒> <ファイル> <grep 正規表現>
waitfor() { local t=0; while ! grep -q -- "$3" "$2" 2>/dev/null; do /bin/sleep 0.5; t=$((t+1)); [ $t -ge $(( $1 * 2 )) ] && { echo "timeout waiting for '$3' in $2"; return 1; }; done; return 0; }
alive() { for pg in $(cat $FB/audit/pgids 2>/dev/null); do kill -0 -- -$pg 2>/dev/null && echo "pg $pg alive"; done; }
s3ls() { (cd $FB/s3 && find . -path ./pools_r2_fake00001 -prune -o -print | sort); }
# reset: 偽の box を作り直し(setup.sh)、監査用の上書き(S3・flock・sleep・偽 HF・止め所)を戻す。S3 と HF も初期化
reset() {
  killall_fake
  (cd /Users/USER/dev/PARC2026_pre && bash work/fakebox/setup.sh >/dev/null)
  cp $AUD/overlay/bin/* $FB/bin/; cp $AUD/overlay/fake/* $FB/fake/; chmod +x $FB/bin/*
  mkdir -p $FB/audit; rm -rf $FB/fakehf; cp -R $AUD/fakehf $FB/fakehf
  rm -rf $FB/hf $FB/s3 $FB/s3_staging_*; cp -R $AUD/hf_seed $FB/hf; mkdir -p $FB/s3
  echo tok > $FB/home/data/parc/.hf_token_models; echo tok > $FB/home/data/parc/.hf_token
  : > $FB/push.log; : > $FB/hf.log
  FAKE_PUSH_SLEEP=0 parc-home-sync data-push
  echo "== reset done"
}
