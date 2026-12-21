"""Step 3: fruit training of MARS, OSNet-AIN and AFLink (no plant leakage).

    python scripts/03_train.py defaults          # Cutie (queued for Colab) and Ultrack (here) at defaults on the training takes
    python scripts/03_train.py dataset           # build pseudo-identity crops and tracklets from those two runs
    python scripts/03_train.py train --device cuda   # on Colab: learning rate on fold 0, then 4 folds + final model, 3 models

Training order per appearance model: the 3 learning-rate candidates on fold 0, the best one is fixed, then
folds 1–3 and the final model. Every finished model/fold is skipped on restart (its summary exists).
"""
import argparse
import json

import _setup  # noqa: F401
from fruit_tracking.config import read_config
from fruit_tracking.runner import report_failures, run_local, write_queue
from fruit_tracking.search import default_jobs
from fruit_tracking.training import aflink, appearance
from fruit_tracking.training.dataset import build, training_takes
from fruit_tracking.training.folds import groups, model_dir

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("action", choices=["defaults", "dataset", "train"])
parser.add_argument("--device", default="cuda")
args = parser.parse_args()

if args.action == "defaults":
    takes = [t.name for t in training_takes()]
    print(f"{len(takes)} training takes (one per view)")
    write_queue([default_jobs("cutie", takes, "cuda")], "training_defaults")
    report_failures(run_local([default_jobs("ultrack", takes, "cpu")]))

elif args.action == "dataset":
    print(json.dumps(build(), indent=1))

else:
    folds = [*range(len(groups())), None]           # None = final model on all plants
    for model in ("mars", "osnet_ain"):
        for rate in read_config("training.yaml")["appearance"]["learning_rates"]:
            if not (model_dir(0) / f"{model}_summary_lr{rate:g}.json").exists():
                appearance.train(model, 0, rate, args.device)
        rate = appearance.best_learning_rate(model)
        print(f"{model}: learning rate {rate:g} (best on fold 0)")
        for fold in folds:
            if fold != 0 and not (model_dir(fold) / f"{model}_summary_lr{rate:g}.json").exists():
                appearance.train(model, fold, rate, args.device)
            if not appearance.choose(model, fold, rate):
                print(f"{model} fold {fold}: no fruit model (did not pass); 'fruit' configurations will fail for these plants")
    for fold in folds:
        if not (model_dir(fold) / "aflink_summary.json").exists():
            aflink.train(fold, args.device)
