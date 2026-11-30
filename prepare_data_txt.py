import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "data_txt"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
# SHA-256 of the five reference manifests per dataset, using UTF-8 and LF.
REFERENCE_SPLITS = {
    "CASIA": "7f52eab4444493309aa47146c7b1ed54394353bae65d4aac09f10f0bf08d5053",
    "CUMT": "6524c84348932fee2d334faebdfd1f7d7a105e3ab7dc900b27e8f2fafd85757d",
    "PolyU": "485c0e8d37bb0bc444d7f79215d313d3a0028a0c053f617c2cdcb2bde9d42b1c",
    "tongji": "7edccac2322ad17b0bf44e2e7d39854930a4425f4e16b15b069fbadb7524e03a",
}


def rel(path):
    return path.relative_to(ROOT).as_posix()


def collect(root, session):
    files = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTS:
            identity = path.parent.name
            files[(identity, session, path.name)] = path
    return files


def val_count(n):
    if n < 4:
        return 0
    return min(n - 1, max(2, round(n * VAL_RATIO)))


def build_dataset(name, palm_roots, vein_roots, single_prefix, pair_prefix,
                  group_fn=None, *, output_dir=None, verify_reference=False):
    for _, root in palm_roots + vein_roots:
        if not root.is_dir():
            raise ValueError(f"{name}: missing input directory {rel(root)}")
    palm = {}
    vein = {}
    for session, root in palm_roots:
        palm.update(collect(root, session))
    for session, root in vein_roots:
        vein.update(collect(root, session))

    keys = sorted(set(palm) & set(vein))
    if not keys:
        raise ValueError(f"{name}: no matched palmprint and palm-vein files were found")
    identities = sorted({key[0] for key in keys})
    label_by_id = {identity: i for i, identity in enumerate(identities)}
    group_fn = group_fn or (lambda identity: identity)

    groups = sorted({group_fn(identity) for identity in identities})
    rng = random.Random(SEED)
    rng.shuffle(groups)
    train_groups = set(groups[: int(len(groups) * TRAIN_RATIO)])

    by_identity = defaultdict(list)
    for key in keys:
        by_identity[key[0]].append(key)

    split_by_key = {}
    for identity, identity_keys in by_identity.items():
        identity_keys = sorted(identity_keys)
        if group_fn(identity) not in train_groups:
            for key in identity_keys:
                split_by_key[key] = "test"
            continue

        rng.shuffle(identity_keys)
        n_val = val_count(len(identity_keys))
        for key in identity_keys[:n_val]:
            split_by_key[key] = "val"
        for key in identity_keys[n_val:]:
            split_by_key[key] = "train"

    palm_lines, vein_lines = [], []
    pair_lines = {"train": [], "val": [], "test": []}
    for key in keys:
        identity = key[0]
        label = label_by_id[identity]
        split = split_by_key[key]
        palm_path = rel(palm[key])
        vein_path = rel(vein[key])
        palm_lines.append(f"{palm_path} {label} {split}\n")
        vein_lines.append(f"{vein_path} {label} {split}\n")
        pair_lines[split].append(f"{palm_path} {vein_path} {label}\n")

    manifests = {
        f"{single_prefix}_palmprint_list.txt": "".join(palm_lines),
        f"{single_prefix}_palmvein_list.txt": "".join(vein_lines),
        **{f"{pair_prefix}_phase2_{split}.txt": "".join(lines) for split, lines in pair_lines.items()},
    }
    if verify_reference:
        digest = sha256()
        for filename, contents in sorted(manifests.items()):
            digest.update(filename.encode("utf-8") + b"\0")
            digest.update(contents.encode("utf-8"))
        if digest.hexdigest() != REFERENCE_SPLITS[name]:
            raise ValueError(f"{name}: reference split mismatch. Check the input ROI inventory and filenames.")
        print(f"{name}: reference split verified")

    output_dir = OUT if output_dir is None else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, contents in manifests.items():
        (output_dir / filename).write_text(contents, encoding="utf-8")

    print(
        f"{name}: identities={len(identities)}, pairs={len(keys)}, "
        f"train={len(pair_lines['train'])}, val={len(pair_lines['val'])}, test={len(pair_lines['test'])}"
    )


def main():
    parser = argparse.ArgumentParser(description="Generate paired and single-modality split manifests.")
    parser.add_argument("--dataset", choices=[*REFERENCE_SPLITS, "all"], default="all")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--verify-reference", action="store_true",
                        help="Require the generated manifests to match the reference split before writing them.")
    args = parser.parse_args()

    datasets = {
        "CASIA": ([("", DATA / "CASIA" / "vi")], [("", DATA / "CASIA" / "ir")], "CASIA", "CASIA",
                  lambda identity: identity.split("_")[0]),
        "CUMT": ([("", DATA / "CUMT" / "palmprint")], [("", DATA / "CUMT" / "palmvein")], "CUMT", "CUMT"),
        "PolyU": ([("", DATA / "PolyU" / "Red")], [("", DATA / "PolyU" / "NIR")], "PolyU", "polyu"),
        "tongji": (
            [("session1", DATA / "tongji" / "palm_session1"), ("session2", DATA / "tongji" / "palm_session2")],
            [("session1", DATA / "tongji" / "vein_session1"), ("session2", DATA / "tongji" / "vein_session2")],
            "tongji", "tongji",
        ),
    }
    for name in (datasets if args.dataset == "all" else (args.dataset,)):
        try:
            build_dataset(name, *datasets[name], output_dir=args.output_dir, verify_reference=args.verify_reference)
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
