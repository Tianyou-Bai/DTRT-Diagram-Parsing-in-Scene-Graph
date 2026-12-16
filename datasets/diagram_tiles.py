"""Shared tiling geometry for whole-diagram evaluation and graph export."""

import torch
from torchvision.ops import batched_nms


def tile_origins(length, size, overlap):
    if length <= size:
        return [0]
    span = length - size
    count = (span + size - overlap - 1) // (size - overlap)
    return [round(i * span / count) for i in range(count + 1)]


def tile_boxes(width, height, size, overlap):
    return [(x, y, min(x + size, width), min(y + size, height))
            for y in tile_origins(height, size, overlap)
            for x in tile_origins(width, size, overlap)]


def map_boxes(boxes, tile):
    from util.box_ops import box_cxcywh_to_xyxy
    x, y, right, bottom = tile
    return (box_cxcywh_to_xyxy(boxes).clamp(0, 1)
            * boxes.new_tensor((right - x, bottom - y, right - x, bottom - y))
            + boxes.new_tensor((x, y, x, y)))


def merge_boxes(boxes, scores, labels, threshold, limit):
    # Bound the work of NMS for large diagrams. The final limit is per class,
    # as in COCOeval.
    merged = []
    for label in labels.unique():
        indices = (labels == label).nonzero(as_tuple=True)[0]
        indices = indices[scores[indices].topk(min(limit * 4, len(indices))).indices]
        selection = batched_nms(boxes[indices], scores[indices], labels[indices], threshold)
        merged.append(indices[selection[:limit]])
    return torch.cat(merged) if merged else labels.new_empty(0)
