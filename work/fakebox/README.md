# 偽の box(box_chain.sh の通し試験、2026-09-30)

box で初めて通る経路を、GPU・HF・LIBERO なしで Mac 上で通す。学習(`train_oft_sft.py`)・焼き(`soup_from_adapters.py`)・
評価サーバ(`oft_server_ab.py`)・評価(`collect_dpo.py`)・配合(`make_mix.py`)・zip(`make_sub_zip.sh`)・`parc-home-sync` を
偽物に差し替え、HF に触る python は失敗させる(`bin/python3`)。

    bash work/fakebox/setup.sh          # /tmp/fakebox に box の置き場(~/data/parc・/work・kit・印・小さなマニフェスト)を作る
    cd /tmp/fakebox/work && export HOME=/tmp/fakebox/home ROOT=/tmp/fakebox/work PATH=/tmp/fakebox/bin:$PATH HF_PAYLOAD=fake/repo
    LANE=train LEGS="r2main r2no90" bash kit/oft_gpu/box_chain.sh      # 学習レーン
    LANE=eval  LEGS="r2main r2no90" RUN_AB=0 bash kit/oft_gpu/box_chain.sh   # 評価レーン(先に起動してもよい)
    FAKE_DIE_AT=20000 ...                # 学習を途中で落とす(再開点から続くかを見る)

- 偽の学習は `FAKE_NMUL`(本数の倍率)で n_main を変えられる(`--resume` の照合の試験用)。
- 待ちの `sleep 300` を速めるには `/tmp/fakebox/bin/sleep`(0.2 秒)を置く。
- Mac の bash 3.2 と BSD のコマンドで回るので、box(bash 5・GNU)だけの挙動(flock など)は試せない。
- 偽の評価サーバは統計(norm_stats)を使わないので、評価サーバ固有の誤り(09/30 の libero_90x の鍵)は拾えない。実物のコードを読むこと。

## audit/: 実物の box に寄せた版(09/30 点検 4 回目)
上の偽の box に、枠切れの再現に要るものを足したもの。`source work/fakebox/audit/lib.sh; reset` で /tmp/fakebox を作り直して上書きする。
- S3: `parc-home-sync data-push` は ~/data を写し、終わったときだけ S3 に載る。`data-pull` は載ったものだけを戻す(= push した分しか新しいインスタンスに残らない)。
- flock: fcntl で util-linux の flock と同じに振る舞う(Mac には flock が無く、box だけの経路を通らないため)。
- HF: `fakehf/huggingface_hub`(ローカルのフォルダに上げ下ろし)。`hf_up`・`ckpt_push`・途中 ckpt の評価(s65)が実際に走る。
- 止め所: `FAKE_HANG_AT`(学習を止める)・`FAKE_PUSH_SLEEP` / `FAKE_HF_SLOW_DST` / `FAKE_SOUP_SLEEP`(遅くして途中で殺す)・`FAKE_HF_FAIL_DST`(上げを失敗させる)。
- 道具: `lane <ログ名> ENV=...`(レーンを別のプロセスグループで起動)、`newinst`(全部殺して /work を kit だけにし ~/data を空に = 新しいインスタンス)。
- 台本 `sc_*.sh`: `bash work/fakebox/audit/sc_full.sh`(両レーンを途中で殺して新しいインスタンスで再開)、`sc_e.sh`(本命 r2eb を途中で殺して再開、zip・評価まで)、
  `sc_pullfail.sh`(data-pull の失敗)、`sc_c3.sh`(アダプタの HF 退避の途中で死ぬ)、`sc_s65.sh`(途中 ckpt の評価の途中で評価レーンを起こし直す)、`sc_lock.sh`(錠の待ち)ほか。
  ログは /tmp/fakebox/audit/。偽の finrepo の evaluate.sh は空なので、公式 tier1 はいつも「n_tasks=0」になる(試せない)。
