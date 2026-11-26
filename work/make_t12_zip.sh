#!/bin/zsh
# T1/T2 提出 zip(f5rep ckpt_27000、t2 66.9% / t1 89.4%)を作って Mac に落とす。
#  容量: 先に T3 zip の転送完了と 45k 評価の終了を待ち、Pod 側の T3 zip を消してから焼く。
H=root@POD_IP; PT=17018
S="ssh -p $PT -o ConnectTimeout=20 $H"
say() { echo "$(date '+%m/%d %H:%M') $*" }

say "1) T3 zip の転送完了を待つ"
for i in $(seq 1 120); do
  pgrep -f "scp .*sub_t3oft27000.zip" > /dev/null || break
  sleep 30
done
local_sz=$(stat -f%z ~/Downloads/sub_t3oft27000.zip 2>/dev/null || echo 0)
say "   Mac 側 $((local_sz/1000000)) MB"
say "   sha256 照合"
want=$(cut -d" " -f1 ~/Downloads/sub_t3oft27000.zip.sha256)
got=$(shasum -a 256 ~/Downloads/sub_t3oft27000.zip | cut -d" " -f1)
if [ "$want" = "$got" ]; then say "   一致 $got"; else say "   ★ 不一致 want=$want got=$got"; exit 1; fi

say "2) 45k の評価が終わるのを待つ"
for i in $(seq 1 120); do
  eval $S "'ps -eo args | grep -c \"[r]p_t3_oft.sh\"'" | grep -q "^0$" && break
  sleep 60
done
say "   評価終了"

say "3) Pod の T3 zip を消して枠を作り、f5rep 27k を焼いて zip"
eval $S "'bash /workspace/w2/make_t12_zip.sh'"
say "4) Mac へ転送"
scp -P $PT -o ServerAliveInterval=30 $H:/workspace/w2/zips/sub_f5rep27000.zip.sha256 ~/Downloads/ || exit 1
scp -P $PT -o ServerAliveInterval=30 $H:/workspace/w2/zips/sub_f5rep27000.zip ~/Downloads/ || exit 1
want2=$(cut -d" " -f1 ~/Downloads/sub_f5rep27000.zip.sha256)
got2=$(shasum -a 256 ~/Downloads/sub_f5rep27000.zip | cut -d" " -f1)
[ "$want2" = "$got2" ] && say "T12_ZIP_DONE 一致 $got2" || say "★ T1/T2 zip の sha 不一致"
