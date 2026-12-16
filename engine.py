# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Copyright (c) Institute of Information Processing, Leibniz University Hannover.

"""
Train and eval functions used in main.py
"""
import math
import sys
from typing import Iterable
import numpy as np

import torch

from datasets.coco_eval import CocoEvaluator
from datasets import transforms as T
from datasets.diagram_tiles import map_boxes, merge_boxes, tile_boxes
import util.misc as utils
from util import box_ops
from util.box_ops import rescale_bboxes
from lib.evaluation.sg_eval import BasicSceneGraphEvaluator, calculate_mR_from_evaluator_list


def sgcls_predictions(outputs, batch, gt, iou_threshold):
    entity_scores, entity_classes = outputs['pred_logits'][batch, :len(gt)].softmax(-1)[:, :-1].max(-1)
    roles = []
    valid = torch.ones(outputs['sub_boxes'][batch].shape[0], dtype=torch.bool, device=gt.device)
    for role in ('sub', 'obj'):
        iou = box_ops.box_iou(box_ops.box_cxcywh_to_xyxy(outputs[role + '_boxes'][batch]),
                              box_ops.box_cxcywh_to_xyxy(gt))[0]
        best, node = iou.max(-1)
        valid &= best >= iou_threshold
        roles.append((gt[node], entity_classes[node], entity_scores[node]))
    return roles, valid


def tiled_predictions(model, image, target, device, args):
    windows = tile_boxes(image.width, image.height, args.dtrt_eval_tile_size, args.dtrt_tile_overlap)
    normalize = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    det_boxes, det_scores, det_labels, graph_parts = [], [], [], []
    core = getattr(model, 'module', model)
    for offset in range(0, len(windows), args.dtrt_tile_batch):
        tiles = windows[offset:offset + args.dtrt_tile_batch]
        images, local_targets = [], []
        for tile in tiles:
            x, y, right, bottom = tile
            if args.dtrt_sgcls:
                crop, local = T.crop(image, target, (y, x, bottom - y, right - x))
                tensor, local = normalize(crop, local)
                local_targets.append({k: v.to(device) for k, v in local.items()})
            else:
                tensor, _ = normalize(image.crop(tile), None)
            images.append(tensor.to(device))
        predictions = core(images, targets=local_targets if args.dtrt_sgcls else None)
        for i, tile in enumerate(tiles):
            rel = predictions['rel_logits'][i].softmax(-1)[:, 1:-1]
            if args.dtrt_sgcls:
                gt = local_targets[i]['boxes']
                if not len(gt):
                    continue
                roles, valid = sgcls_predictions(predictions, i, gt, args.sg_iou_thresh)
                rel = rel[valid]
                roles = [(box[valid], cls[valid], prob[valid]) for box, cls, prob in roles]
            else:
                scores, labels = predictions['pred_logits'][i].softmax(-1)[:, :-1].max(-1)
                det_boxes.append(map_boxes(predictions['pred_boxes'][i], tile))
                det_scores.append(scores)
                det_labels.append(labels)
                roles = []
                for role in ('sub', 'obj'):
                    prob, cls = predictions[role + '_logits'][i].softmax(-1)[:, :-1].max(-1)
                    roles.append((predictions[role + '_boxes'][i], cls, prob))
            if len(rel):
                sub, obj = roles
                graph_parts.append((map_boxes(sub[0], tile), map_boxes(obj[0], tile),
                                    sub[1], obj[1], sub[2], obj[2], rel))
    detections = None
    if det_boxes:
        boxes, scores, labels = map(torch.cat, (det_boxes, det_scores, det_labels))
        valid = (boxes[:, 2:] > boxes[:, :2]).all(-1)
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        cutoff = args.coco_max_dets[-1] if args.coco_max_dets else 100
        keep = merge_boxes(boxes, scores, labels, 0.5, cutoff)
        detections = dict(boxes=boxes[keep].cpu(), scores=scores[keep].cpu(), labels=labels[keep].cpu())

    names = ('sub_boxes', 'obj_boxes', 'sub_classes', 'obj_classes', 'sub_scores', 'obj_scores', 'rel_scores')
    if not graph_parts:
        return detections, dict(zip(names, (np.empty((0, 4)), np.empty((0, 4)),
                                          np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                                          np.empty(0), np.empty(0), np.empty((0, args.num_rel_classes - 1)))))
    sub, obj, sub_cls, obj_cls, sub_score, obj_score, rel = map(torch.cat, zip(*graph_parts))
    strength = sub_score * obj_score * rel.max(-1)[0]
    cutoff = max(max(args.sg_recall_ks, default=0), len(target['rel_annotations']), 1)
    ranked = strength.topk(min(len(strength), cutoff * 4)).indices
    # Suppress duplicate triplets across overlapping tiles using both endpoint boxes.
    boxes = torch.cat((sub[ranked], obj[ranked]))
    tags = torch.cat((sub_cls[ranked], obj_cls[ranked]))
    scores = strength[ranked].repeat(2)
    nodes = merge_boxes(boxes, scores, tags, 0.5, len(boxes))
    links = []
    for start in range(0, len(boxes), 1024):
        stop = start + 1024
        iou = box_ops.box_iou(boxes[start:stop], boxes[nodes])[0].nan_to_num()
        best, index = (iou * (tags[start:stop, None] == tags[nodes])).max(-1)
        raw_id = torch.arange(start, min(stop, len(boxes)), device=boxes.device)
        links.append(torch.where(best >= 0.5, nodes[index], raw_id))
    s, o = torch.cat(links).chunk(2)
    keys = zip(s.tolist(), o.tolist(), rel[ranked].argmax(-1).tolist())
    keep, seen = [], set()
    for i, key in enumerate(keys):
        if key not in seen:
            seen.add(key)
            keep.append(i)
            if len(keep) == cutoff:
                break
    arrays = (sub, obj, sub_cls, obj_cls, sub_score, obj_score, rel)
    return detections, dict(zip(names, (value[ranked[keep]].cpu().numpy() for value in arrays)))

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0):
    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('sub_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('obj_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('rel_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))

    header = 'Epoch: [{}]'.format(epoch)
    core_model = getattr(model, 'module', model)
    is_dtrt = hasattr(core_model, 'denoising_queries')
    print_freq = 20 if is_dtrt else 500

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples, targets=targets) if is_dtrt else model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        optimizer.zero_grad()
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(sub_error=loss_dict_reduced['sub_error'])
        metric_logger.update(obj_error=loss_dict_reduced['obj_error'])
        metric_logger.update(rel_error=loss_dict_reduced['rel_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, base_ds, device, args):
    model.eval()
    criterion.eval()

    tiled = getattr(args, 'dtrt_eval_tile_size', 0)
    sgcls = getattr(args, 'dtrt_sgcls', False)
    metric_logger = utils.MetricLogger(delimiter="  ")
    if not tiled:
        for name in ('class_error', 'sub_error', 'obj_error', 'rel_error'):
            metric_logger.add_meter(name, utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # initilize evaluator
    # TODO merge evaluation programs
    if args.dataset in ['vg', 'pid2graph', 'ed']:
        evaluator = BasicSceneGraphEvaluator.all_modes(
            multiple_preds=False,
            recall_ks=args.sg_recall_ks,
            iou_thresh=args.sg_iou_thresh)
        if args.eval:
            evaluator_list = []
            for index, name in enumerate(data_loader.dataset.rel_categories):
                if index == 0:
                    continue
                evaluator_list.append((index, name, BasicSceneGraphEvaluator.all_modes(
                    recall_ks=args.sg_recall_ks,
                    iou_thresh=args.sg_iou_thresh)))
        else:
            evaluator_list = None
    else:
        from lib.openimages_evaluation import task_evaluation_sg
        all_results = []

    iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    coco_evaluator = None if sgcls else CocoEvaluator(base_ds, iou_types, max_dets=args.coco_max_dets)

    for batch in metric_logger.log_every(data_loader, 10 if tiled else 100, header):
        if tiled:
            image, target = batch[0]
            detections, relations = tiled_predictions(model, image, target, device, args)
            image_id = target['image_id'].item()
            if coco_evaluator is not None:
                coco_evaluator.update({image_id: detections})
            accumulate_relations(target, target['boxes'].numpy(), relations, evaluator, evaluator_list,
                                 'sgcls' if sgcls else 'sgdet')
            continue

        samples, targets = batch
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples, targets=targets) if getattr(args, 'dtrt_sgcls', False) else model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
                             **loss_dict_reduced_scaled,
                             **loss_dict_reduced_unscaled)
        metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(sub_error=loss_dict_reduced['sub_error'])
        metric_logger.update(obj_error=loss_dict_reduced['obj_error'])
        metric_logger.update(rel_error=loss_dict_reduced['rel_error'])

        if args.dataset in ['vg', 'pid2graph', 'ed']:
            evaluate_rel_batch(outputs, targets, evaluator, evaluator_list, args.sg_iou_thresh)
        else:
            evaluate_rel_batch_oi(outputs, targets, all_results)

        if coco_evaluator is not None:
            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
            results = postprocessors['bbox'](outputs, orig_target_sizes)
            res = {target['image_id'].item(): output for target, output in zip(targets, results)}
            coco_evaluator.update(res)

    if args.dataset in ['vg', 'pid2graph', 'ed']:
        mode = 'sgcls' if getattr(args, 'dtrt_sgcls', False) else 'sgdet'
        evaluators = [evaluator[mode]]
        if evaluator_list is not None:
            evaluators.extend(item[2][mode] for item in evaluator_list)
        local = [item.recall_by_image for item in evaluators]
        gathered = utils.all_gather(local)
        for i, item in enumerate(evaluators):
            combined = {}
            for shard in gathered:
                combined.update(shard[i])
            for cutoff, values in item.result_dict[mode + '_recall'].items():
                values[:] = [recall[cutoff] for recall in combined.values()]
        sg_stats = evaluator[mode].print_stats()
    else:
        from lib.openimages_evaluation import task_evaluation_sg
        task_evaluation_sg.eval_rel_results(all_results, 100, do_val=True, do_vis=False)

    if args.eval and args.dataset in ['vg', 'pid2graph', 'ed']:
        calculate_mR_from_evaluator_list(evaluator_list, mode)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count}
    if args.dataset in ['vg', 'pid2graph', 'ed']:
        stats.update({mode + '_' + k: value for k, value in sg_stats.items()})
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()

    return stats, coco_evaluator

def evaluate_rel_batch(outputs, targets, evaluator, evaluator_list, iou_threshold=0.5):
    mode = 'sgcls' if outputs.get('sgcls', False) else 'sgdet'
    for batch, target in enumerate(targets):
        if not len(target['rel_annotations']):
            continue
        target_bboxes_scaled = rescale_bboxes(target['boxes'].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy() # recovered boxes with original size

        sub_bboxes_scaled = rescale_bboxes(outputs['sub_boxes'][batch].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy()
        obj_bboxes_scaled = rescale_bboxes(outputs['obj_boxes'][batch].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy()

        pred_sub_scores, pred_sub_classes = torch.max(outputs['sub_logits'][batch].softmax(-1)[:, :-1], dim=1)
        pred_obj_scores, pred_obj_classes = torch.max(outputs['obj_logits'][batch].softmax(-1)[:, :-1], dim=1)
        rel_scores = outputs['rel_logits'][batch].softmax(-1)[:, 1:-1]

        if mode == 'sgcls':
            roles, valid = sgcls_predictions(outputs, batch, target['boxes'], iou_threshold)
            scale = target['orig_size'].flip(0).cpu()
            sub_bboxes_scaled, obj_bboxes_scaled = [
                rescale_bboxes(box[valid].cpu(), scale).numpy() for box, _, _ in roles]
            pred_sub_classes, pred_obj_classes = [cls[valid] for _, cls, _ in roles]
            pred_sub_scores, pred_obj_scores = [score[valid] for _, _, score in roles]
            rel_scores = rel_scores[valid]
        pred_entry = {'sub_boxes': sub_bboxes_scaled,
                      'sub_classes': pred_sub_classes.cpu().clone().numpy(),
                      'sub_scores': pred_sub_scores.cpu().clone().numpy(),
                      'obj_boxes': obj_bboxes_scaled,
                      'obj_classes': pred_obj_classes.cpu().clone().numpy(),
                      'obj_scores': pred_obj_scores.cpu().clone().numpy(),
                      'rel_scores': rel_scores.cpu().clone().numpy()}

        accumulate_relations(target, target_bboxes_scaled, pred_entry, evaluator, evaluator_list, mode)


def accumulate_relations(target, boxes, predictions, evaluator, evaluator_list, mode):
    relations = target['rel_annotations'].cpu().numpy()
    if not len(relations):
        return
    gt = {'gt_classes': target['labels'].cpu().numpy(), 'gt_relations': relations, 'gt_boxes': boxes}
    image_id = target['image_id'].item()
    evaluator[mode].evaluate_scene_graph_entry(gt, predictions, image_id=image_id)
    for pred_id, _, evaluator_rel in evaluator_list or ():
        subset = relations[relations[:, -1] == pred_id]
        if len(subset):
            evaluator_rel[mode].evaluate_scene_graph_entry(
                dict(gt, gt_relations=subset), predictions, image_id=image_id)


def evaluate_rel_batch_oi(outputs, targets, all_results):

    for batch, target in enumerate(targets):
        target_bboxes_scaled = rescale_bboxes(target['boxes'].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy() # recovered boxes with original size

        sub_bboxes_scaled = rescale_bboxes(outputs['sub_boxes'][batch].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy()
        obj_bboxes_scaled = rescale_bboxes(outputs['obj_boxes'][batch].cpu(), torch.flip(target['orig_size'],dims=[0]).cpu()).clone().numpy()

        pred_sub_scores, pred_sub_classes = torch.max(outputs['sub_logits'][batch].softmax(-1)[:, :-1], dim=1)
        pred_obj_scores, pred_obj_classes = torch.max(outputs['obj_logits'][batch].softmax(-1)[:, :-1], dim=1)

        rel_scores = outputs['rel_logits'][batch][:, :-1].softmax(-1)

        relation_idx = target['rel_annotations'].cpu().numpy()
        gt_sub_boxes = target_bboxes_scaled[relation_idx[:, 0]]
        gt_sub_labels = target['labels'][relation_idx[:, 0]].cpu().clone().numpy()
        gt_obj_boxes = target_bboxes_scaled[relation_idx[:, 1]]
        gt_obj_labels = target['labels'][relation_idx[:, 1]].cpu().clone().numpy()

        img_result_dict = {'sbj_boxes': sub_bboxes_scaled,
                           'sbj_labels': pred_sub_classes.cpu().clone().numpy(),
                           'sbj_scores': pred_sub_scores.cpu().clone().numpy(),
                           'obj_boxes': obj_bboxes_scaled,
                           'obj_labels': pred_obj_classes.cpu().clone().numpy(),
                           'obj_scores': pred_obj_scores.cpu().clone().numpy(),
                           'prd_scores': rel_scores.cpu().clone().numpy(),
                           'image': str(target['image_id'].item())+'.jpg',
                           'gt_sbj_boxes': gt_sub_boxes,
                           'gt_sbj_labels': gt_sub_labels,
                           'gt_obj_boxes': gt_obj_boxes,
                           'gt_obj_labels': gt_obj_labels,
                           'gt_prd_labels': relation_idx[:, 2]
                           }
        all_results.append(img_result_dict)
