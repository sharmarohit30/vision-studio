"""Convert official COCO 2017 ZIPs into Vision Studio train/val/test folders."""
import argparse
import json
import random
import shutil
from pathlib import Path
from zipfile import ZipFile


def read_annotations(archive, split):
    with archive.open(f"annotations/instances_{split}.json") as source:
        return json.load(source)


def write_split(root, split, archive, source_split, annotations, image_ids):
    destination = root / split
    images_dir = destination / "images"
    images_dir.mkdir(parents=True)
    images = [image for image in annotations["images"] if image["id"] in image_ids]
    for image in images:
        name = image["file_name"]
        if name != Path(name).name or not name.endswith(".jpg"):
            raise ValueError(f"Unexpected COCO filename: {name}")
        with archive.open(f"{source_split}/{name}") as source, (images_dir / name).open("xb") as target:
            shutil.copyfileobj(source, target)
    filtered = {
        **annotations,
        "images": images,
        "annotations": [
            annotation for annotation in annotations["annotations"]
            if annotation["image_id"] in image_ids
        ],
    }
    (destination / "annotations.json").write_text(json.dumps(filtered))


def prepare(source, output, validation_count, seed, train_count=None):
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    with ZipFile(source / "annotations_trainval2017.zip") as metadata:
        train = read_annotations(metadata, "train2017")
        test = read_annotations(metadata, "val2017")
    train_ids = sorted({image["id"] for image in train["images"]})
    test_ids = {image["id"] for image in test["images"]}
    if not 0 < validation_count < len(train_ids) or not test_ids:
        raise ValueError("Use a positive validation count smaller than the training set and a nonempty test set.")
    if test_ids.intersection(train_ids):
        raise ValueError("COCO train and test image IDs overlap.")
    rng = random.Random(seed)
    validation_ids = set(rng.sample(train_ids, validation_count))
    candidates = sorted(set(train_ids) - validation_ids)
    if train_count is not None and not 0 < train_count <= len(candidates):
        raise ValueError(f"Train count must be between 1 and {len(candidates)}.")
    training_ids = set(candidates if train_count is None else rng.sample(candidates, train_count))
    with ZipFile(source / "train2017.zip") as archive:
        write_split(output, "train", archive, "train2017", train, training_ids)
        write_split(output, "val", archive, "train2017", train, validation_ids)
    with ZipFile(source / "val2017.zip") as archive:
        write_split(output, "test", archive, "val2017", test, test_ids)
    report = {"source": "COCO 2017", "validation_seed": seed,
              "train": len(training_ids),
              "val": validation_count, "test": len(test_ids)}
    (output / "split.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory with the three official ZIPs")
    parser.add_argument("--output", type=Path, default=Path("data/coco"))
    parser.add_argument("--validation-count", type=int, default=5000)
    parser.add_argument("--train-count", type=int, help="Number of distinct training images; default uses all remaining images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.validation_count, args.seed, args.train_count)))


if __name__ == "__main__":
    main()
