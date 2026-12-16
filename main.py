# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Copyright (c) Institute of Information Processing, Leibniz University Hannover.

import argparse
import datetime
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

import datasets
import util.misc as utils
from datasets import build_dataset, get_coco_api_from_dataset
from engine import evaluate, train_one_epoch
from models import build_model


def load_checkpoint(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--model', choices=('reltr', 'dtrt'), default='reltr')
    parser.add_argument('--dynamic_swin_weights', default='')
    parser.add_argument('--dtrt_keep_ratios', default='0.7,0.5,0.3')
    parser.add_argument('--dtrt_recon_layers', default=3, type=int)
    parser.add_argument('--dtrt_triplet_layers', default=9, type=int)
    parser.add_argument('--dtrt_sampling_points', default=4, type=int)
    parser.add_argument('--dtrt_sample_bias', default=0.8, type=float)
    parser.add_argument('--dtrt_region_weight', default=0.6, type=float)
    parser.add_argument('--dtrt_dn_groups', default=1, type=int)
    parser.add_argument('--dtrt_sigma_small', default=0.03, type=float)
    parser.add_argument('--dtrt_sigma_large', default=0.15, type=float)
    parser.add_argument('--dtrt_budget_coef', default=1.0, type=float)
    parser.add_argument('--dtrt_cdn_coef', default=1.0, type=float)
    parser.add_argument('--dtrt_max_side', default=1024, type=int)
    parser.add_argument('--dtrt_train_tile_size', default=0, type=int)
    parser.add_argument('--dtrt_eval_tile_size', default=0, type=int)
    parser.add_argument('--dtrt_tile_overlap', default=128, type=int)
    parser.add_argument('--dtrt_tile_batch', default=2, type=int)
    parser.add_argument('--dtrt_sgcls', action='store_true')
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--restart_lr_schedule', action='store_true',
                        help='Resume optimizer state and start a new DTRT schedule using the CLI learning rates')
    parser.add_argument('--lr_warmup_epochs', default=5, type=int)
    parser.add_argument('--save_best_metric', default='',
                        help='Validation statistic to maximize and save as checkpoint_best.pth')
    parser.add_argument('--batch_size', default=2, type=int)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=150, type=int)
    parser.add_argument('--lr_drop', default=100, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help='gradient clipping max norm')

    # Model parameters
    parser.add_argument('--frozen_weights', type=str, default=None,
                        help="Path to the pretrained model. If set, only the mask head will be trained")
    parser.add_argument('--pretrained', default='', help='load matching weights from a checkpoint before fine-tuning')
    # * Backbone
    parser.add_argument('--backbone', default='swin_t', type=str,
                        help="Name of the backbone to use. Supports torchvision ResNet and Swin variants")
    parser.add_argument('--no_backbone_pretrained', action='store_true',
                        help="Do not load torchvision ImageNet weights when constructing the backbone")
    parser.add_argument('--dilation', action='store_true',
                        help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    parser.add_argument('--swin_prune_keep_ratios', default='0.9,0.7,0.5', type=str,
                        help="Comma-separated keep ratios for token pruning after Swin stages")
    parser.add_argument('--swin_prune_stages', default='3,5,7', type=str,
                        help="Comma-separated torchvision Swin feature stage indices where pruning is applied")
    parser.add_argument('--disable_swin_token_pruning', action='store_true',
                        help="Disable token pruning for Swin backbones")
    parser.add_argument('--enable_token_reconstruction', action='store_true',
                        help="Add a reconstruction branch to supervise pruned Swin tokens")
    parser.add_argument('--token_recon_loss_coef', default=1.0, type=float,
                        help="Loss weight for token reconstruction")
    parser.add_argument('--token_recon_all_tokens', action='store_true',
                        help="Reconstruct all valid tokens instead of only the pruned ones")
    parser.add_argument('--swin_img_size', default=224, type=int,
                        help="Fixed square input size used by Swin transforms")
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                        help="Type of positional embedding to use on top of the image features")

    # * Transformer
    parser.add_argument('--enc_layers', default=6, type=int,
                        help="Number of encoding layers in the transformer")
    parser.add_argument('--dec_layers', default=6, type=int,
                        help="Number of decoding layers in the transformer")
    parser.add_argument('--dim_feedforward', default=2048, type=int,
                        help="Intermediate size of the feedforward layers in the transformer blocks")
    parser.add_argument('--hidden_dim', default=256, type=int,
                        help="Size of the embeddings (dimension of the transformer)")
    parser.add_argument('--dropout', default=0.1, type=float,
                        help="Dropout applied in the transformer")
    parser.add_argument('--nheads', default=8, type=int,
                        help="Number of attention heads inside the transformer's attentions")
    parser.add_argument('--num_entities', default=100, type=int,
                        help="Number of query slots")
    parser.add_argument('--num_triplets', default=200, type=int,
                        help="Number of query slots")
    parser.add_argument('--pre_norm', action='store_true')

    # Loss
    parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false',
                        help="Disables auxiliary decoding losses (loss at each layer)")
    # * Matcher
    parser.add_argument('--set_cost_class', default=1, type=float,
                        help="Class coefficient in the matching cost")
    parser.add_argument('--set_cost_bbox', default=5, type=float,
                        help="L1 box coefficient in the matching cost")
    parser.add_argument('--set_cost_giou', default=2, type=float,
                        help="giou box coefficient in the matching cost")
    parser.add_argument('--set_iou_threshold', default=0.7, type=float,
                        help="giou box coefficient in the matching cost")

    # * Loss coefficients
    parser.add_argument('--bbox_loss_coef', default=5, type=float)
    parser.add_argument('--giou_loss_coef', default=2, type=float)
    parser.add_argument('--rel_loss_coef', default=1, type=float)
    parser.add_argument('--eos_coef', default=0.1, type=float,
                        help="Relative classification weight of the no-object class")

    # dataset parameters
    parser.add_argument('--dataset', default='vg')
    parser.add_argument('--ann_path', default='./data/vg/', type=str)
    parser.add_argument('--img_folder', default='data/vg/images/', type=str)
    parser.add_argument('--num_classes', default=None, type=int,
                        help='number of entity classes, excluding the no-object class')
    parser.add_argument('--num_rel_classes', default=None, type=int,
                        help='number of predicate classes, excluding the no-relation class')
    parser.add_argument('--sg_recall_ks', default='20,50,100', type=str,
                        help='comma-separated scene graph recall cutoffs')
    parser.add_argument('--sg_iou_thresh', default=0.5, type=float,
                        help='IoU threshold for scene graph subject/object matching')
    parser.add_argument('--coco_max_dets', default=None, type=str,
                        help='comma-separated COCO maxDets, e.g. 1,10,100 or 1,10,800')

    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=2, type=int)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    parser.add_argument('--return_interm_layers', action='store_true',
                        help="Return the fpn if there is the tag")
    return parser


def restart_scheduler(optimizer, epochs, warmup):
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs - warmup)
    if warmup == 0:
        return cosine
    linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.25, total_iters=warmup)
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[linear, cosine], milestones=[warmup])


def main(args):
    utils.init_distributed_mode(args)
    if args.restart_lr_schedule and (args.model != 'dtrt' or not args.resume or args.eval):
        raise ValueError('--restart_lr_schedule requires DTRT training with --resume')
    if args.model == 'dtrt':
        if args.dtrt_eval_tile_size and args.dataset not in ('vg', 'pid2graph', 'ed'):
            raise ValueError('Tiled DTRT evaluation requires PID2Graph, ED or VG annotations')
        if args.dtrt_eval_tile_size and (
                args.dtrt_eval_tile_size > args.dtrt_max_side
                or not 0 <= args.dtrt_tile_overlap < args.dtrt_eval_tile_size
                or args.dtrt_tile_batch < 1):
            raise ValueError('DTRT evaluation tiles must fit at native scale with a valid overlap and batch size')
        if args.dtrt_sgcls and not args.eval:
            raise ValueError('--dtrt_sgcls requires --eval')
        if args.eval and not (args.pretrained or args.resume):
            raise ValueError('DTRT evaluation requires --resume or --pretrained')
        if args.resume:
            args.dynamic_swin_weights = ''
    args.sg_recall_ks = [int(k) for k in args.sg_recall_ks.split(',') if k]
    if args.coco_max_dets is not None:
        args.coco_max_dets = [int(k) for k in args.coco_max_dets.split(',') if k]
        if len(args.coco_max_dets) != 3 or sorted(set(args.coco_max_dets)) != args.coco_max_dets or args.coco_max_dets[0] < 1:
            raise ValueError('--coco_max_dets requires three strictly increasing positive limits')
    print("git:\n  {}\n".format(utils.get_sha()))
    if args.frozen_weights is not None:
        assert args.masks, "Frozen training is meant for segmentation only"
    print(args)

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model, criterion, postprocessors = build_model(args)
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    param_dicts = [
        {"params": [p for n, p in model_without_ddp.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model_without_ddp.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr,
                                  weight_decay=args.weight_decay)
    if args.model == 'dtrt':
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    else:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)

    dataset_train = build_dataset(image_set='train', args=args)
    dataset_val = build_dataset(image_set='val', args=args)
    if args.model == 'dtrt':
        train_paths = {im['file_name'] for im in dataset_train.coco.imgs.values()}
        eval_paths = {im['file_name'] for im in dataset_val.coco.imgs.values()}
        overlap = train_paths & eval_paths
        if overlap:
            raise ValueError('DTRT annotation splits have {} shared image paths. '
                             'Prepare disjoint splits with tools/split_dtrt_data.py.'.format(len(overlap)))
        if not args.resume:
            from collections import Counter
            counts = Counter()
            for image_id in dataset_train.ids:
                objects = dataset_train.coco.imgToAnns[image_id]
                relations = dataset_train.rel_annotations.get(str(image_id), [])
                counts.update((objects[s]['category_id'], r, objects[o]['category_id'])
                              for s, o, r in relations)
            model_without_ddp.set_triplet_priors([key for key, _ in counts.most_common(args.num_triplets)])

    if args.distributed:
        sampler_train = DistributedSampler(dataset_train)
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)

    data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                                   collate_fn=utils.collate_fn, num_workers=args.num_workers)
    tiled_eval = args.model == 'dtrt' and args.dtrt_eval_tile_size
    data_loader_val = DataLoader(dataset_val, 1 if tiled_eval else args.batch_size, sampler=sampler_val,
                                 drop_last=False, collate_fn=list if tiled_eval else utils.collate_fn,
                                 num_workers=0 if tiled_eval else args.num_workers)

    base_ds = get_coco_api_from_dataset(dataset_val)

    if args.frozen_weights is not None:
        checkpoint = load_checkpoint(args.frozen_weights)
        model_without_ddp.detr.load_state_dict(checkpoint['model'])

    output_dir = Path(args.output_dir)
    if args.pretrained:
        checkpoint = load_checkpoint(args.pretrained)
        checkpoint_model = checkpoint['model'] if 'model' in checkpoint else checkpoint
        model_state = model_without_ddp.state_dict()
        matched_state = {}
        skipped = []
        for k, v in checkpoint_model.items():
            if k in model_state and model_state[k].shape == v.shape:
                matched_state[k] = v
            else:
                skipped.append(k)
        model_state.update(matched_state)
        model_without_ddp.load_state_dict(model_state)
        print('Loaded {} tensors from pretrained checkpoint; skipped {} tensors'.format(
            len(matched_state), len(skipped)))

    best_metrics = {}
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        model_without_ddp.load_state_dict(checkpoint['model'], strict=True)
        best_metrics = checkpoint.get('best_metrics', {}).copy()
        # del checkpoint['optimizer']
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            args.start_epoch = checkpoint['epoch'] + 1
            optimizer.load_state_dict(checkpoint['optimizer'])
            schedule_state = checkpoint['lr_scheduler']
            if args.restart_lr_schedule:
                remaining = args.epochs - args.start_epoch
                if not 0 <= args.lr_warmup_epochs < remaining:
                    raise ValueError('Warmup must be shorter than the remaining training run')
                for group, lr in zip(optimizer.param_groups, (args.lr, args.lr_backbone)):
                    group['lr'] = group['initial_lr'] = lr
                lr_scheduler = restart_scheduler(optimizer, remaining, args.lr_warmup_epochs)
                print('Restarted LR at epoch {} of {}, warmup {} epochs, current LR {}, peak LR {}'.format(
                    args.start_epoch + 1, args.epochs, args.lr_warmup_epochs,
                    [group['lr'] for group in optimizer.param_groups], [args.lr, args.lr_backbone]))
            else:
                if '_schedulers' in schedule_state:
                    warmup = schedule_state['_milestones'][0]
                    cosine_epochs = schedule_state['_schedulers'][1]['T_max']
                    lr_scheduler = restart_scheduler(optimizer, warmup + cosine_epochs, warmup)
                    optimizer.load_state_dict(checkpoint['optimizer'])
                lr_scheduler.load_state_dict(schedule_state)
        elif args.restart_lr_schedule:
            raise ValueError('This checkpoint lacks optimizer or scheduler state')

    if args.eval:
        if args.resume:
            print('It is the {}th checkpoint'.format(checkpoint.get('epoch', 'unknown')))
        test_stats, coco_evaluator = evaluate(model, criterion, postprocessors, data_loader_val, base_ds, device, args)
        if args.output_dir and coco_evaluator is not None:
            utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, output_dir / "eval.pth")
        return

    print("Start training")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            sampler_train.set_epoch(epoch)
        train_stats = train_one_epoch(model, criterion, data_loader_train, optimizer, device, epoch, args.clip_max_norm)
        lr_scheduler.step()
        if args.output_dir:
            checkpoint_paths = [output_dir / 'checkpoint.pth'] # anti-crash
            # extra checkpoint before LR drop and every 5 epochs
            if (epoch + 1) % args.lr_drop == 0 or (epoch + 1) % 5 == 0:
                checkpoint_paths.append(output_dir / f'checkpoint{epoch:04}.pth')
            for checkpoint_path in checkpoint_paths:
                utils.save_on_master({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'epoch': epoch,
                    'args': args,
                    'best_metrics': best_metrics.copy(),
                }, checkpoint_path)

        test_stats, coco_evaluator = evaluate(model, criterion, postprocessors, data_loader_val, base_ds, device, args)

        if args.save_best_metric:
            metric = args.save_best_metric
            if not metric.startswith('test_') or metric[5:] not in test_stats:
                raise ValueError('Unknown validation metric: {}'.format(metric))
            score = float(test_stats[metric[5:]])
            if score > best_metrics.get(metric, float('-inf')):
                best_metrics[metric] = score
                if args.output_dir:
                    best_path = output_dir / 'checkpoint_best.pth'
                    temporary_path = output_dir / 'checkpoint_best.pth.partial'
                    utils.save_on_master({
                        'model': model_without_ddp.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                        'epoch': epoch,
                        'args': args,
                        'best_metrics': best_metrics.copy(),
                    }, temporary_path)
                    if utils.is_main_process():
                        temporary_path.replace(best_path)
                print('New best {}: {:.8f} at epoch {}'.format(metric, score, epoch + 1))

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'test_{k}': v for k, v in test_stats.items()},
                     'epoch': epoch,
                     'n_parameters': n_parameters}

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

            # for evaluation logs
            if coco_evaluator is not None:
                (output_dir / 'eval').mkdir(exist_ok=True)
                if "bbox" in coco_evaluator.coco_eval:
                    filenames = ['latest.pth']
                    if epoch % 50 == 0:
                        filenames.append(f'{epoch:03}.pth')
                    for name in filenames:
                        torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                   output_dir / "eval" / name)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('RelTR training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
