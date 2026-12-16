"""Create disjoint COCO/relationship splits from the local PID2Graph conversion."""

import argparse
import gzip
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/pid2graph"))
    parser.add_argument("--output", type=Path, default=Path("data/pid2graph_dtrt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("{} already exists".format(args.output))
    source = args.source / "train.json"
    opener = open
    if not source.exists():
        source = source.with_suffix(".json.gz")
        opener = gzip.open
    with opener(source, "rt", encoding="utf-8") as stream:
        coco = json.load(stream)
    with (args.source / "rel.json").open(encoding="utf-8") as stream:
        relations = json.load(stream)
    images = sorted(coco["images"], key=lambda image: image["id"])
    if len(images) < 3 or len({im["id"] for im in images}) != len(images) or \
            len({im["file_name"] for im in images}) != len(images):
        parser.error("Expected at least three images with unique IDs and file names.")
    random.Random(args.seed).shuffle(images)
    n = max(1, round(len(images) * 0.1))
    splits = {"val": images[:n], "test": images[n:2 * n], "train": images[2 * n:]}
    rel = {"rel_categories": relations["rel_categories"]}
    args.output.mkdir(parents=True)
    for name, examples in splits.items():
        ids = {im["id"] for im in examples}
        data = dict(coco, images=examples, annotations=[
            obj for obj in coco["annotations"] if obj["image_id"] in ids])
        with gzip.open(args.output / (name + ".json.gz"), "wt", encoding="utf-8") as stream:
            json.dump(data, stream, separators=(",", ":"))
        rel[name] = {str(image_id): relations["train"].get(str(image_id), [])
                     for image_id in sorted(ids)}
        print("{}: {}".format(name, len(ids)))
    (args.output / "rel.json").write_text(json.dumps(rel, separators=(",", ":")), encoding="utf-8")
    source_meta = args.source / "meta.json"
    if source_meta.exists():
        (args.output / "meta.json").write_bytes(source_meta.read_bytes())


if __name__ == "__main__":
    main()
