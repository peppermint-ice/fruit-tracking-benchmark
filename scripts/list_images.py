"""Print the frame images of a job's takes, relative to `image_prefix_from` (for staging them on a node's disk).

    python scripts/list_images.py JOB.json
"""
import json
import sys

import _setup  # noqa: F401
from fruit_tracking.config import paths
from fruit_tracking.data import Take, TakeId

prefix = paths()["image_prefix_from"].rstrip("/") + "/"
for name in json.load(open(sys.argv[1]))["takes"]:
    with Take(TakeId.parse(name)) as take:
        for frame in take.frames:
            print(frame["image"][len(prefix):] if frame["image"].startswith(prefix) else frame["image"])
