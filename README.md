# DTRT: Dynamically Tokenized Relation Transformer

Official implementation for **End-to-End Hyper-Relational Information Extraction for Engineering Diagrams via Dynamically Tokenized Relation Transformer**.

DTRT targets engineering diagram digitization. Instead of treating symbols, lines, and text as separate detection subtasks, it formulates diagram parsing as end-to-end scene/hyper-relational graph generation: entities are detected, component relations are predicted, and textual labels can be organized as qualifiers for entities or relations.

## Run DTRT on this host

```bash
cd /mnt/ShareDB_6TB/baitianyou/RelTR
bash tools/train_dtrt.sh
bash tools/train_dtrt.sh --eval --resume ckpt/dtrt_pid2graph_tiled/checkpoint.pth
bash tools/train_dtrt.sh --eval --dtrt_sgcls --resume ckpt/dtrt_pid2graph_tiled/checkpoint.pth
```

The launcher selects `--model dtrt`, the existing `pid_rec` environment, and the
disjoint PID2Graph split in `data/pid2graph_dtrt` (610 train, 76 validation,
76 test, seed 42). The original converted splits share all 762 images.
Training uses entity-centered 1024-pixel crops at native resolution. Validation
and test process overlapping crops at the same scale and merge detections and
relationships in whole-diagram coordinates. Relations whose endpoints cannot fit
in one tile still count in the recall denominator. SGCLS receives annotated boxes
and reports relation metrics only. Set both `--dtrt_train_tile_size 0` and
`--dtrt_eval_tile_size 0` to process whole images. Use
`--dtrt_keep_ratios 1,1,1 --dtrt_recon_layers 0` to disable pruning and reconstruction.
This architecture uses a new checkpoint layout. Start with the DynamicSwin-T
weights when migrating a run from the previous DTRT architecture.

The checkpoint at `ckpt/dynamic_swin_t.pth` supplies the Swin-T feature
extractor and the first compatible 384-channel scorer. The other official
scorers use the same 384-channel width. DTRT learns the 192- and 768-channel
scorers during training. See [DynamicViT](https://github.com/raoyongming/DynamicViT)
and `tools/DynamicViT.LICENSE`.

### Export a diagram graph

```bash
p=../miniconda3/envs/pid_rec
LD_LIBRARY_PATH="$p/lib:${LD_LIBRARY_PATH:-}" "$p/bin/python" infer_dtrt.py \
  --image "PID2Graph/Complete/Dataset PID/377.png" \
  --checkpoint ckpt/dtrt_pid2graph_tiled/checkpoint.pth \
  --schema tools/dtrt_pid2graph_schema.json \
  --output outputs/diagram.json
```

Graph export uses the checkpoint's evaluation tile settings by default. Use
`--tile-size` and `--tile-overlap` to override them.

The paper's qualifier setup requires COCO annotations for symbols and text,
plus `rel.json` containing `[subject_index, object_index, predicate_id]`
triplets. Endpoint indices are zero based within each image's annotation list.
Predicate ID 0 is reserved for background. Configure class counts in the CLI
and category IDs in the graph schema. For ED data in the same format, use
`--dataset ed --sg_recall_ks 50,100,200` with your annotation and image paths.
The supplied local PID2Graph split has only `connected_to`.

The schema specifies `text_category_ids`, `symbol_qualifier_relation_ids` and
`connection_qualifier_relation_ids`. The exporter runs the pretrained
PP-OCRv5 recognizer from `.dtrt-ocr-venv` on detected text boxes. For a
connection qualifier encoded as a symbol-to-text pseudo-triplet, it attaches
the text to the nearest predicted connection incident to that symbol. The
JSON also includes unassigned qualifiers.

### Implementation choices

DTRT uses 6 entity decoder layers, 9 triplet layers, and 3 RGB reconstruction
decoder layers by default. Retention budgets are 70%, 50%, and 30% at the last
three Swin stages. Training and inference rank tokens the same way. Training
uses a straight-through gate and a retention loss. Inference gathers retained
tokens inside each Swin window. The training
reconstructor uses a causal decoder with cross-attention to retained tokens
inside each window. The relation decoder samples four feature scales with
bilinear interpolation and offsets biased toward the subject/object midpoint.
The entity decoder also samples the stride-4 features. MQS mixes spatially
anchored proposals with learned grid queries. CDN scales the perturbation to
each box and separates noisy anchors from regular queries.

The local split and annotation schema define a different experiment from the
paper's P&ID and ED benchmarks. The commands below describe the RelTR baseline.

## Core Claims

- **End-to-end diagram parsing**: DTRT predicts diagram entities and relation triplets in one framework, reducing hand-built multi-stage parsing pipelines.
- **Hyper-relational knowledge graph output**: the model is designed for structured engineering knowledge extraction rather than only bounding-box localization.
- **Dynamic tokenization**: low-value visual tokens are pruned inside the Swin visual backbone to reduce computation on high-resolution diagrams.
- **Reconstruction-supervised pruning**: an optional reconstruction branch supervises token scorers, helping preserve thin lines, text, and other details that are easy to discard.
- **Engineering-diagram focus**: the code is configured for P&ID-style diagram parsing through PID2Graph and keeps the original Visual Genome/Open Images paths for compatibility.

The paper reports strong performance on P&IDs and electrical diagrams, including **94.84% R@1000 on P&IDs** and **92.52% R@200 on EDs**, with substantially reduced computation from dynamic tokenization. Exact reproduction requires the paper data splits, annotations, and checkpoint configuration.

## Repository Layout

```text
.
├── main.py                         # training/evaluation entrypoint
├── inference.py                    # single-image inference entrypoint
├── models/                         # DTRT/RelTR model, transformer, backbone, matcher
├── datasets/                       # COCO-style datasets, transforms, evaluation hooks
├── lib/                            # scene graph and Open Images evaluation utilities
├── tools/                          # PID2Graph preparation and training scripts
├── data/                           # dataset metadata/annotations, not committed
└── ckpt/                           # checkpoints, not committed
```

Large artifacts such as datasets, generated annotations, checkpoints, logs, and caches are intentionally ignored by `.gitignore`.

## Installation

Create an environment with PyTorch, torchvision, scipy, pycocotools, and matplotlib. A recent torchvision version is required for Swin backbones.

```bash
conda create -n dtrt python=3.10 -y
conda activate dtrt
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
conda install scipy matplotlib -y
pip install pycocotools
```

For the original Visual Genome/Open Images evaluation utilities, compile the box intersection extension:

```bash
cd lib/fpn
sh make.sh
cd ../..
```

## Data Preparation

### PID2Graph / P&ID

Place the PID2Graph raw files under:

```text
PID2Graph/Complete/
```

If using a compressed local copy, extract it before training:

```bash
tar --use-compress-program=zstd -xf PID2Graph.tar.zst
```

Then generate the local annotation files:

```bash
python tools/prepare_pid2graph.py
```

The generated structure is:

```text
data/pid2graph/
├── train.json.gz
├── val.json.gz
├── test.json.gz
└── rel.json
```

`tools/prepare_pid2graph.py` writes compressed split annotations by default. The dataset loader accepts either `.json` or `.json.gz`, so the same `--ann_path data/pid2graph/` option works for training and evaluation. Use `--no_gzip_annotations` only if plain JSON files are required.

Train and evaluate with:

```bash
--dataset pid2graph \
--img_folder PID2Graph/Complete/ \
--ann_path data/pid2graph/
```

### Visual Genome / Open Images

The original RelTR data paths are retained for compatibility. Follow `data/README.md` and use this structure:

```text
data/
├── vg/
│   ├── train.json
│   ├── val.json
│   ├── test.json
│   ├── rel.json
│   └── images/
└── oi/
    ├── train.json
    ├── val.json
    ├── test.json
    ├── rel.json
    └── images/
```

## Model Options

### Backbone

Swin is the default backbone:

```bash
--backbone swin_t
```

Supported torchvision backbones include:

- `swin_t`, `swin_s`, `swin_b`
- `swin_v2_t`, `swin_v2_s`, `swin_v2_b`
- `resnet50` and other original torchvision ResNet variants



### Dynamic Tokenization

Token pruning is enabled for Swin by default:

```bash
--swin_prune_keep_ratios 0.9,0.7,0.5 \
--swin_prune_stages 3,5,7
```

Use `--disable_swin_token_pruning` for a non-pruned Swin baseline.

### Reconstruction Branch

Enable reconstruction-supervised pruning with:

```bash
--enable_token_reconstruction \
--token_recon_loss_coef 1.0
```

By default, reconstruction loss is applied to pruned valid tokens only. Add `--token_recon_all_tokens` to supervise all valid tokens.

## Training

### P&ID Fine-Tuning

Run the PID2Graph fine-tuning baseline:

```bash
bash tools/finetune_pid2graph.sh
```

### DTRT with Dynamic Tokenization

Run Swin + token pruning:

```bash
bash tools/finetune_pid2graph_swin_prune.sh
```

Equivalent key options:

```bash
python main.py \
  --dataset pid2graph \
  --img_folder PID2Graph/Complete/ \
  --ann_path data/pid2graph/ \
  --backbone swin_t \
  --swin_img_size 224 \
  --swin_prune_keep_ratios 0.9,0.7,0.5 \
  --swin_prune_stages 3,5,7 \
  --num_classes 11 \
  --num_rel_classes 2 \
  --num_entities 800 \
  --num_triplets 900 \
  --batch_size 1 \
  --output_dir ckpt/pid2graph_swin_t_prune
```

### DTRT with Reconstruction-Supervised Pruning

Run Swin + token pruning + reconstruction loss:

```bash
bash tools/finetune_pid2graph_swin_prune_recon.sh
```

If your conda environment is not named `reltr`, set:

```bash
RELTR_CONDA_ENV=my_env bash tools/finetune_pid2graph_swin_prune_recon.sh
```

## Evaluation

PID2Graph / P&ID:

```bash
python main.py \
  --dataset pid2graph \
  --img_folder PID2Graph/Complete/ \
  --ann_path data/pid2graph/ \
  --backbone swin_t \
  --swin_img_size 224 \
  --num_classes 11 \
  --num_rel_classes 2 \
  --num_entities 800 \
  --num_triplets 900 \
  --sg_recall_ks 20,50,100,200 \
  --coco_max_dets 1,10,300 \
  --eval \
  --batch_size 1 \
  --resume ckpt/YOUR_CHECKPOINT.pth
```


```

## Inference

Run image inference with a trained checkpoint:

```bash
python inference.py --img_path demo/vg1.jpg --resume ckpt/YOUR_CHECKPOINT.pth
```

For engineering diagrams, use a checkpoint trained with matching class/relation definitions.



## Citation

If this code or paper helps your research, please cite DTRT:

```bibtex
@inproceedings{bai2026dtrt,
  title={End-to-End Hyper-Relational Information Extraction for Engineering Diagrams via Dynamically Tokenized Relation Transformer},
  author={Bai, Tianyou and Zhang, Yan-Ming and Zhang, Zixiang and Zhou, Jibin and Yin, Fei and Liu, Cheng-Lin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}
```

This project builds on RelTR:

```bibtex
@article{cong2023reltr,
  title={Reltr: Relation transformer for scene graph generation},
  author={Cong, Yuren and Yang, Michael Ying and Rosenhahn, Bodo},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2023},
  publisher={IEEE}
}
```
