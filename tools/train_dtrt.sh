#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

env_dir=${DTRT_ENV_DIR:-../miniconda3/envs/pid_rec}
export LD_LIBRARY_PATH="$env_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
annotations=${DTRT_ANNOTATIONS:-data/pid2graph_dtrt}
if [[ ! -d "$annotations" && "$annotations" == data/pid2graph_dtrt ]]; then
  "$env_dir/bin/python" tools/split_dtrt_data.py
fi

launcher=("$env_dir/bin/python" -u)
if [[ ${DTRT_GPUS:-1} != 1 ]]; then
  launcher+=(-m torch.distributed.run --standalone --nproc_per_node "$DTRT_GPUS")
fi
exec "${launcher[@]}" main.py --model dtrt --dataset pid2graph \
    --img_folder PID2Graph/Complete --ann_path "$annotations" \
    --dynamic_swin_weights ckpt/dynamic_swin_t.pth \
    --num_classes 11 --num_rel_classes 2 --num_entities 192 --num_triplets 256 \
    --dtrt_train_tile_size 1024 --dtrt_eval_tile_size 1024 --dtrt_tile_overlap 192 \
    --sg_recall_ks 1000,2000 --coco_max_dets 1,10,800 \
    --batch_size 2 --epochs 200 --lr 2e-4 --lr_backbone 2e-5 \
    --num_workers 2 --output_dir ckpt/dtrt_pid2graph_tiled "$@"
