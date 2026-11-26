#!/usr/bin/env bash
# A100 に「学習だけ」の環境を作る。評価用 L4 VM より大幅に簡単。
#
#   ローカル:  bash work/gcp_a100_setup.sh create      # VM を建てる（在庫を順に試す）
#              bash work/gcp_a100_setup.sh push        # 重み・データ・スクリプトを送る
#              bash work/gcp_a100_setup.sh bench       # ★ 20 step だけ流して速度を実測する
#              bash work/gcp_a100_setup.sh train 3000  # 本走
#              bash work/gcp_a100_setup.sh pull        # チェックポイントを回収
#              bash work/gcp_a100_setup.sh stop        # 課金を止める（環境は残る）
#
# ## 評価 VM との違い
# **LIBERO / robosuite / MuJoCo が要らない。**シミュレータを回さないので、
# 評価 VM で詰まった描画まわり（EGL vendor、bddl/init の解決、`np.float_`）は全部無関係。
# 必要なのは torch + lerobot + 重み + 収集済み npz だけ。
#
# ## 評価 VM から引き継ぐ罠（学習でも踏む）
# 1. **gcc-12**。HWE カーネルは gcc-12 ビルドで、既定の gcc-11 だと NVIDIA モジュールが全滅する
# 2. **ドライバ 610**。torch 2.11.0 は cu130 ビルドで、550(CUDA 12.4) だと is_available() が False
# 3. **PaliGemma のトークナイザは gated**。提出 zip の hf_cache(67MB) を持ち込む
# 4. **`pkill -f train_dpo` は自分の SSH を殺す**。`[t]rain_dpo` と書く
#
# ## Ubuntu 22.04 を選ぶ理由
# python3.10.12 が標準で、採点環境と一致する。学習だけなら必須ではないが、
# 保存した重みをそのまま提出物に載せるので、揃えておく方が安全。
set -euo pipefail

VM=${VM:-parc-a100}
PROJ=$(gcloud config get-value project 2>/dev/null)
R=$(cd "$(dirname "$0")/.." && pwd)
# A100 は在庫が薄い。ゾーン × マシンタイプを順に試す
ZONES=(us-central1-a us-central1-b us-central1-c us-central1-f us-west1-b
       us-east1-b asia-northeast1-a asia-northeast1-c)
TYPES=(a2-highgpu-1g)      # A100 40GB ×1。80GB が要るなら a2-ultragpu-1g

zone_of() { gcloud compute instances list --filter="name=$VM" --format='value(zone)' | head -1; }
ssh_() { gcloud compute ssh "$VM" --zone "$(zone_of)" --command "$1"; }

case "${1:-}" in

create)
  for z in "${ZONES[@]}"; do for t in "${TYPES[@]}"; do
    echo "試行: $z / $t"
    if gcloud compute instances create "$VM" --zone "$z" --machine-type "$t" \
        --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud \
        --boot-disk-size 200GB --boot-disk-type pd-balanced \
        --maintenance-policy TERMINATE --restart-on-failure 2>/dev/null; then
      echo "★ 作成: $VM ($z / $t)"
      # ★ 作成コマンドが返っても sshd はまだ立っていない（RUNNING から 30〜60 秒）。
      # 直後に ssh すると Connection refused。ここで待たないと setup が空振りする。
      for i in $(seq 1 30); do
        if gcloud compute ssh "$VM" --zone "$z" --command 'echo SSH_OK' 2>/dev/null \
             | grep -q SSH_OK; then
          echo "  SSH 疎通 OK（${i} 回目）"
          # 保険の自動停止。**再起動すると消えるので張り直すこと**
          gcloud compute ssh "$VM" --zone "$z" --command 'sudo shutdown -h +360' >/dev/null 2>&1
          echo "  6 時間後の自動停止を設定した"
          exit 0
        fi
        sleep 20
      done
      echo "★ 10 分待っても SSH が通らない。手動で確認すること" >&2
      exit 1
    fi
  done; done
  echo "★ 全ゾーンで STOCKOUT。時間を置くか a2-ultragpu-1g を試す" >&2; exit 1
  ;;

setup)
  ssh_ '
    set -e
    # ★ これが無いと debconf がプロンプトを出し、SSH の非対話実行では標準入力が無いので
    # **永久に待つ**（libmagickwand-dev で 12 分固まった）。-y -qq だけでは防げない。
    export DEBIAN_FRONTEND=noninteractive
    sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc-12 python3-pip python3-venv build-essential
    # 知覚オーグメント SFT を回す場合に要る。劣化 5 種のうち motion_blur だけ
    # wand(ImageMagick) を使い、無いと 1 タイプだけ静かに落ちる。
    # glass/zoom/fog/gaussian は skimage + numpy だけで動く。
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libmagickwand-dev
    sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 120
    sudo update-alternatives --set gcc /usr/bin/gcc-12
    # ドライバ 610（cu130 の torch に要る。550 だと is_available() が False）
    if ! nvidia-smi >/dev/null 2>&1; then
      wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
      sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update -qq
      sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-drivers
    fi
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    python3 -m venv ~/venv
    ~/venv/bin/pip install -q --upgrade pip
  '
  echo "★ requirements は push 後に入れる（提出物のものをそのまま使う）"
  ;;

push)
  Z=$(zone_of)
  # 重み 7.5GB + hf_cache 67MB。提出 zip から取り出したものをそのまま送る
  echo "重みを送信中（7.5GB。回線次第で 10〜30 分）…"
  tar -C /tmp/mpsw -cf - model_weights | gcloud compute ssh "$VM" --zone "$Z" \
    --command 'mkdir -p ~/w && tar -C ~/w -xf -'
  echo "収集データを送信中（$(du -sh "$R/work/dpo_data" | cut -f1)）…"
  tar -C "$R/work" -cf - dpo_data | gcloud compute ssh "$VM" --zone "$Z" \
    --command 'mkdir -p ~/w/work && tar -C ~/w/work -xf -'
  echo "スクリプトと vendor を送信中…"
  # 学習スクリプトは 2 系統とも送る（DPO=手 / オーグメント SFT=目）。
  # 劣化の実装は LIBERO-plus の env_wrapper から import するので、その 1 ファイルも要る。
  tar -C "$R/work" -cf - train_dpo_a100.py train_aug_sft.py dpo_data_loader.py \
      repack/requirements.txt repack/vendor \
    | gcloud compute ssh "$VM" --zone "$Z" --command 'tar -C ~/w/work -xf -'
  echo "劣化実装（env_wrapper.py）を送信中…"
  tar -C "$R/work" -cf - degradations.py train_aug_sft.py \
      2>/dev/null \
    | gcloud compute ssh "$VM" --zone "$Z" --command "tar -C ~/w/work -xf -" || \
    echo "  ※ env_wrapper の送信に失敗。オーグメント SFT を回すなら手当てが要る"
  ssh_ '~/venv/bin/pip install -q -r ~/w/work/repack/requirements.txt && \
        ~/venv/bin/pip install -q scikit-image Wand peft && \
        ~/venv/bin/python -c "import torch;print(\"torch\",torch.__version__,\"cuda\",torch.cuda.is_available())"'
  ;;

bench)
  # ★ 本走の前に必ずこれを流す。MPS からの外挿は 2 倍の幅がある（10.5h か 5.3h か決まらない）
  ssh_ 'cd ~/w && HF_HUB_CACHE=~/w/model_weights/hf_cache HF_HOME=~/w/model_weights/hf_cache \
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        ~/venv/bin/python work/train_dpo_a100.py --steps 20 --log-every 5 \
          --save-every 100000 --policy ~/w/model_weights/policy --data ~/w/work/dpo_data \
          --out ~/w/bench 2>&1 | tail -20'
  echo
  echo "★ 秒/step を見て本走の step 数を決める。参考: A100 X ドル/時"
  echo "   例) 2秒/step なら 3000step=1.7時間=X ドル / 10秒/step なら 3000step=8.3時間=X ドル"
  ;;

train)
  N=${2:-3000}
  ssh_ "cd ~/w && HF_HUB_CACHE=~/w/model_weights/hf_cache HF_HOME=~/w/model_weights/hf_cache \
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        nohup ~/venv/bin/python work/train_dpo_a100.py --steps $N --batch 8 \
          --policy ~/w/model_weights/policy --data ~/w/work/dpo_data --out ~/w/dpo_a100 \
          > ~/train.log 2>&1 & disown; sleep 5; tail -3 ~/train.log"
  echo "★ 進捗: gcloud compute ssh $VM --zone $(zone_of) --command 'tail -f ~/train.log'"
  ;;

log)   ssh_ 'tail -30 ~/train.log' ;;

pull)
  Z=$(zone_of)
  mkdir -p "$R/work/dpo_a100"
  gcloud compute ssh "$VM" --zone "$Z" --command 'tar -C ~/w -cf - dpo_a100' \
    | tar -C "$R/work" -xf -
  echo "★ 回収: $R/work/dpo_a100"
  ;;

stop)  gcloud compute instances stop "$VM" --zone "$(zone_of)"
       echo "★ CPU/GPU の課金は停止。ディスク 200GB のみ約 X ドル/日。再開は 1 分" ;;

*) sed -n '2,12p' "$0"; exit 1 ;;
esac
