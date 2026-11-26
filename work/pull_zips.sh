#!/bin/zsh
# 提出 zip 2 本を Pod から落として sha256 照合する。切れたら再試行(scp は再開できないので消して取り直す)
H=root@POD_IP; PT=17018
cd ~/Downloads
for z in sub_t3_45000 sub_t12_f5rep27000; do
  scp -P $PT -o ConnectTimeout=20 $H:/workspace/w2/zips/$z.zip.sha256 . 2>/dev/null
  want=$(cut -d" " -f1 $z.zip.sha256)
  for i in 1 2 3 4 5; do
    if [ -f $z.zip ]; then
      got=$(shasum -a 256 $z.zip | cut -d" " -f1)
      [ "$want" = "$got" ] && { echo "OK $z 照合一致 $(date '+%H:%M')"; break }
      echo "$z: 不完全($(du -m $z.zip | cut -f1) MB)。取り直す"
      rm -f $z.zip
    fi
    echo "転送 $z 試行 $i $(date '+%H:%M')"
    scp -P $PT -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=10 \
        $H:/workspace/w2/zips/$z.zip . && echo "  転送終了 $(date '+%H:%M')"
  done
done
echo "PULL_ZIPS_DONE $(date '+%m/%d %H:%M')"
ls -la ~/Downloads/*.zip | awk '{print int($5/1000000)" MB", $9}'
