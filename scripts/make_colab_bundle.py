"""Pack what a Colab GPU session needs into one tar (absolute paths, extracted to / on Colab).

    python scripts/make_colab_bundle.py reference_defaults   # a queue written by 02/03/06 (reference_defaults, training_defaults, full)
    python scripts/make_colab_bundle.py --search             # step 4 adaptive search of the GPU methods
    python scripts/make_colab_bundle.py --training           # step 3 training
    python scripts/make_colab_bundle.py reference_defaults --include-images   # frames go inside the tar

Contents: this repository, the queue's job files, the frozen inputs of the queued takes, the pinned author code
and weights of the queued methods, and a list of frame images with their SHA-256. With --include-images the
frames themselves are in the tar (sensible up to a few GB); otherwise the notebook copies them from the Drive
copy of the dataset. Either way the notebook checks every image against its SHA-256. The tar is uploaded to Drive with rclone.
"""
import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

import _setup  # noqa: F401
from fruit_tracking.config import REPO, methods, paths, work_dir
from fruit_tracking.data import Take, TakeId, input_database

AUTHOR_WEIGHT_KEYS = {"xmem": "xmem", "xmempp": "xmempp", "cotracker3": "cotracker3", "tapnextpp": "tapnextpp"}
CHECKPOINT_FILES = {"cutie": ["cutie-base-mega.pth"], "deva": ["DEVA-propagation.pth"]}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("queue", nargs="?")
parser.add_argument("--training", action="store_true")
parser.add_argument("--search", action="store_true")
parser.add_argument("--include-images", action="store_true", help="put the frame images in the tar")
args = parser.parse_args()
if not (args.queue or args.training or args.search):
    parser.error("give a queue name, --search or --training")

root = paths()["data_root"]
files: set[Path] = {paths()["model_assets"], paths()["checkpoints"].parent.parent / "checkpoints.json"}
images: dict[str, str] = {}


def add_author(author_id: str) -> None:
    report = paths()["author_reports"] / f"{author_id}.json"
    files.add(report)
    files.add(root / json.loads(report.read_text())["source_asset"]["path"])


if args.training:
    name = "training"
    files |= set((work_dir("training", "data")).rglob("*"))
    add_author("aflink")
    files |= {paths()["checkpoints"] / "mars-small128_torch.pt", paths()["checkpoints"] / "osnet_ain_ms_d_c.pth.tar",
              paths()["checkpoints"] / "AFLink_epoch20.pth", root / "outputs/tracking_cpu_benchmark_setup/osnet_ain.py"}
else:
    if args.search:
        from fruit_tracking.reference import reviewed_takes
        name = "search"
        gpu_methods = [m for m, i in methods().items() if i["device"] == "gpu"]
        takes = [t.name for t in reviewed_takes()]
        files |= set(paths()["reference"].glob("*.json"))
        files |= {paths()["legacy_reference"] / t / "ground_truth.json" for t in takes}
        files |= {p for m in gpu_methods for p in work_dir("search", m).glob("*.json")}   # earlier rounds, if any
    else:
        name = args.queue
        queue = work_dir("queue", name)
        jobs = [json.loads(p.read_text()) for p in sorted(queue.glob("*.json"))]
        files |= set(queue.glob("*.json"))
        takes = sorted({t for job in jobs for t in job["takes"]})
        gpu_methods = sorted({job["method"] for job in jobs})
    for method in gpu_methods:
        add_author(methods()[method]["author"])
        model_table = json.loads(paths()["model_assets"].read_text())
        for value in model_table.get(AUTHOR_WEIGHT_KEYS.get(method, ""), {}).values():
            files.add(root / value)
        files |= {paths()["checkpoints"] / f for f in CHECKPOINT_FILES.get(method, [])}
    for name_ in takes:
        database = input_database(TakeId.parse(name_))
        files.add(database)
        with Take(TakeId.parse(name_)) as take:
            for frame in take.frames:
                images[frame["image"]] = ""

image_root = os.path.commonpath(list(images)) if images else ""
for path in images:
    images[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
listing = work_dir("colab_bundle") / f"{name}_images.json"
listing.write_text(json.dumps({"image_root": image_root, "files": {os.path.relpath(p, image_root): h for p, h in images.items()}}))
files.add(listing)

target = work_dir("colab_bundle") / f"{name}.tar"
with tarfile.open(target, "w") as tar:
    tar.add(REPO, arcname=str(REPO).lstrip("/"), filter=lambda t: None if "/.git" in t.name or "__pycache__" in t.name else t)
    for f in sorted(p for p in files if p.is_file()):
        tar.add(f, arcname=str(f).lstrip("/"))
    if args.include_images:
        for image in sorted(images):
            tar.add(image, arcname=image.lstrip("/"))
digest = subprocess.run(["sha256sum", str(target)], capture_output=True, text=True, check=True).stdout.split()[0]
(target.with_suffix(".sha256")).write_text(digest + "\n")
print(f"{target}: {target.stat().st_size / 1e9:.2f} GB, {len(images)} frame images listed, sha256 {digest}")
print(f"Upload: rclone copy {target} {paths()['drive_remote']}/colab_bundle/ && rclone copy {target.with_suffix('.sha256')} {paths()['drive_remote']}/colab_bundle/")
