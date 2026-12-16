"""Extract a graph from an entire diagram or from overlapping image tiles."""

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image
import torch
from torchvision.transforms import functional as TF

from datasets.transforms import LimitLongSide
from datasets.diagram_tiles import tile_boxes
from main import get_args_parser, load_checkpoint
from models import build_model
from util import box_ops


def crops(image, tile_size, overlap, max_side):
    width, height = image.size
    resize = LimitLongSide(max_side)
    if not tile_size:
        windows = [(0, 0, width, height)]
    else:
        windows = tile_boxes(width, height, tile_size, overlap)
    for left, top, right, bottom in windows:
        crop = image.crop((left, top, right, bottom))
        w, h = crop.size
        crop, _ = resize(crop, None)
        tensor = TF.normalize(TF.to_tensor(crop), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        yield tensor, (left, top, w, h)


def image_boxes(boxes, tile):
    x, y, w, h = tile
    boxes = box_ops.box_cxcywh_to_xyxy(boxes).clamp(0, 1).cpu()
    return (boxes * boxes.new_tensor((w, h, w, h)) + boxes.new_tensor((x, y, x, y))).tolist()


def class_predictions(logits, first=0):
    return logits.softmax(-1)[0, :, first:-1].max(-1)


def candidates(outputs, tile, score_threshold, top_k):
    escores, classes = class_predictions(outputs["pred_logits"])
    sscore, subjects = class_predictions(outputs["sub_logits"])
    oscore, objects = class_predictions(outputs["obj_logits"])
    rscore, relations = class_predictions(outputs["rel_logits"], first=1)
    score = (sscore * oscore * rscore).cpu()
    order = score.argsort(descending=True)[:top_k].tolist()
    entity_boxes = image_boxes(outputs["pred_boxes"][0], tile)
    subject_boxes = image_boxes(outputs["sub_boxes"][0], tile)
    object_boxes = image_boxes(outputs["obj_boxes"][0], tile)
    entities = [(int(label), box, float(p)) for label, box, p
                in zip(classes.cpu(), entity_boxes, escores.cpu()) if p >= score_threshold]
    classes = torch.stack((subjects, objects, relations), dim=-1).cpu().tolist()
    sscore, oscore = sscore.cpu(), oscore.cpu()
    triplets = [((classes[i][0], subject_boxes[i], float(sscore[i])),
                 (classes[i][1], object_boxes[i], float(oscore[i])),
                 classes[i][2] + 1, float(score[i])) for i in order if score[i] >= score_threshold]
    return entities, triplets


def iou(a, b):
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / max(union, 1e-12)


def center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def line_distance(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / max(1e-12, dx * dx + dy * dy)
    t = min(1.0, max(0.0, t))
    return math.hypot(point[0] - a[0] - t * dx, point[1] - a[1] - t * dy)


def build_graph(entities, triplets, schema, merge_iou, max_triplets):
    names = {int(k): v for k, v in schema["entities"].items()}
    predicates = {int(k): v for k, v in schema["relations"].items()}
    text_ids = set(schema.get("text_category_ids", []))
    node_qualifiers = set(schema.get("symbol_qualifier_relation_ids", []))
    edge_qualifiers = set(schema.get("connection_qualifier_relation_ids", []))
    if node_qualifiers & edge_qualifiers:
        raise ValueError("Symbol qualifier and connection qualifier relation IDs must be disjoint.")
    nodes, by_label = [], {}

    def node_id(candidate):
        label, box, score = candidate
        matching = by_label.setdefault(label, [])
        best = max(matching, key=lambda idx: iou(box, nodes[idx]["bbox"]), default=None)
        if best is not None and iou(box, nodes[best]["bbox"]) >= merge_iou:
            return best
        idx = len(nodes)
        matching.append(idx)
        nodes.append({"id": idx, "category_id": label, "category": names.get(label, str(label)),
                      "bbox": box, "score": score, "qualifiers": []})
        return idx

    for candidate in sorted(entities, key=lambda e: e[2], reverse=True):
        node_id(candidate)
    edges, dangling, pending, seen = [], [], [], set()
    for subject, obj, relation, score in sorted(triplets, key=lambda t: t[3], reverse=True):
        is_qualifier = relation in node_qualifiers or relation in edge_qualifiers
        if is_qualifier and (subject[0] in text_ids) == (obj[0] in text_ids):
            continue
        s, o = node_id(subject), node_id(obj)
        key = (s, o, relation)
        if s == o or key in seen:
            continue
        seen.add(key)
        predicate = predicates.get(relation, str(relation))
        if is_qualifier:
            owner, text = (o, s) if subject[0] in text_ids else (s, o)
            qualifier = {"predicate": predicate, "relation_id": relation, "text_node": text, "score": score}
            if relation in node_qualifiers:
                nodes[owner]["qualifiers"].append(qualifier)
            else:
                pending.append((owner, qualifier))
        elif len(edges) < max_triplets:
            edges.append({"subject": s, "object": o, "predicate": predicate,
                          "relation_id": relation, "score": score, "qualifiers": []})

    for anchor, qualifier in pending:
        incident = [edge for edge in edges if anchor in (edge["subject"], edge["object"])]
        if not incident:
            dangling.append(dict(qualifier, anchor=anchor))
            continue
        point = center(nodes[qualifier["text_node"]]["bbox"])
        nearest = min(incident, key=lambda edge: line_distance(
            point, center(nodes[edge["subject"]]["bbox"]), center(nodes[edge["object"]]["bbox"])))
        nearest["qualifiers"].append(qualifier)

    for edge in edges:
        for role in ("subject", "object"):
            edge[role + "_qualifiers"] = nodes[edge[role]]["qualifiers"]
    return {"nodes": nodes, "relations": edges, "unassigned_connection_qualifiers": dangling}


def recognize_text(image, graph, text_ids, interpreter):
    text_nodes = [node for node in graph["nodes"] if node["category_id"] in text_ids]
    if not text_nodes:
        return
    if not interpreter:
        raise ValueError("Text categories are configured. Supply --ocr-python (PaddleOCR) or --no-ocr.")
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        paths = []
        for node in text_nodes:
            x1, y1, x2, y2 = node["bbox"]
            if x2 <= x1 or y2 <= y1:
                continue
            path = directory / ("{}.png".format(node["id"]))
            image.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))).save(path)
            paths.append(str(path))
        if not paths:
            return
        request = directory / "request.json"
        request.write_text(json.dumps(paths), encoding="utf-8")
        response = directory / "response.json"
        worker = Path(__file__).resolve().parent / "tools" / "dtrt_ocr.py"
        env = dict(os.environ)
        env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        env.setdefault("OMP_NUM_THREADS", "1")
        subprocess.run([interpreter, str(worker), str(request), str(response)], check=True, env=env)
        recognized = json.loads(response.read_text(encoding="utf-8"))
        for node in text_nodes:
            node["text"] = recognized.get(str(node["id"]), "")
        qualifier_groups = [node["qualifiers"] for node in graph["nodes"]]
        qualifier_groups += [edge["qualifiers"] for edge in graph["relations"]]
        qualifier_groups.append(graph["unassigned_connection_qualifiers"])
        for qualifiers in qualifier_groups:
            for qualifier in qualifiers:
                qualifier["text"] = recognized.get(str(qualifier["text_node"]), "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-side", type=int)
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--tile-overlap", type=int)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--merge-iou", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=2000)
    parser.add_argument("--ocr-python", default=str(
        Path(__file__).resolve().parent / ".dtrt-ocr-venv" / "bin" / "python"))
    parser.add_argument("--no-ocr", action="store_true")
    options = parser.parse_args()
    if not 0 < options.merge_iou <= 1 or not 0 <= options.score_threshold <= 1 or options.top_k < 1:
        parser.error("Invalid threshold, merge IoU, or top-k.")
    checkpoint = load_checkpoint(options.checkpoint)
    args = get_args_parser().parse_args([])
    args.__dict__.update(vars(checkpoint["args"]))
    if args.model != "dtrt":
        parser.error("Expected a DTRT checkpoint from main.py.")
    if options.tile_size is None:
        options.tile_size = args.dtrt_eval_tile_size
    if options.tile_overlap is None:
        options.tile_overlap = min(args.dtrt_tile_overlap, max(0, options.tile_size - 1))
    if options.tile_size and not 0 <= options.tile_overlap < options.tile_size:
        parser.error("--tile-overlap must be smaller than --tile-size")
    args.dynamic_swin_weights = ""
    args.device = options.device
    model, _, _ = build_model(args)
    model.load_state_dict(checkpoint["model"])
    model.to(options.device).eval()
    schema = json.loads(options.schema.read_text(encoding="utf-8"))
    with Image.open(options.image) as source:
        image = source.convert("RGB")
    max_side = options.max_side if options.max_side is not None else args.dtrt_max_side
    if max_side < 1 or options.tile_size < 0:
        parser.error("Image sizes must be positive, except tile-size 0 runs on the whole image.")
    entities, triplets = [], []
    with torch.no_grad():
        for tensor, tile in crops(image, options.tile_size, options.tile_overlap, max_side):
            output = model([tensor.to(options.device)])
            objects, relations = candidates(output, tile, options.score_threshold, options.top_k)
            entities.extend(objects)
            triplets.extend(relations)
    graph = build_graph(entities, triplets, schema, options.merge_iou, options.top_k)
    if not options.no_ocr:
        recognize_text(image, graph, set(schema.get("text_category_ids", [])), options.ocr_python)
    graph["image"] = {"width": image.width, "height": image.height}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
