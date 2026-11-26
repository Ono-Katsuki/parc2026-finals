#!/bin/bash
# ★ 11/20 夜 止める前に、止めると消えるコンテナ側(/root/sim・/root/simenv)を /workspace(Pod の永続ディスク 30GB)へ写す。印 PODSAVE_DONE(/workspace/save/DONE)
#   pq20 が終わってから(pq20_done を待つ)。再開のときは /workspace/save/restore.sh。
cd /root || exit 1
until [ -e /root/sim/pq20_done ]; do sleep 20; done
mkdir -p /workspace/save; rm -f /workspace/save/DONE
tar cf /workspace/save/simenv.tar -C /root simenv || { echo "★ simenv 失敗" > /workspace/save/DONE; exit 1; }
tar cf /workspace/save/sim.tar -C /root sim || { echo "★ sim 失敗" > /workspace/save/DONE; exit 1; }
cat > /workspace/save/restore.sh <<'R'
#!/bin/bash
# 止めた Pod を起こした後: コンテナ側を戻す
cd /root && tar xf /workspace/save/simenv.tar && tar xf /workspace/save/sim.tar && echo RESTORE_DONE
R
chmod +x /workspace/save/restore.sh
a=$(tar tf /workspace/save/sim.tar | wc -l); b=$(find /root/sim | wc -l); c=$(tar tf /workspace/save/simenv.tar | wc -l); d=$(find /root/simenv | wc -l)
echo "$(date -u +%H:%M) PODSAVE_DONE sim $a/$b simenv $c/$d $(du -sh /workspace/save | cut -f1) 空き $(df -h /workspace | tail -1 | awk '{print $4}')" > /workspace/save/DONE
