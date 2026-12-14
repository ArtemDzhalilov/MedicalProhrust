"""Add one encoder to two fixed diagnostic heads, using identical T2W images."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0, resnet18

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.classical import logistic, scale_fit, scale_transform
from medicalprohrust.experiments.metrics import bootstrap_counts, weighted_rank_metrics
from scripts.prepare_picai import write_csv, write_json
from scripts.run_picai_t2_native_head import volume_inputs
from scripts.run_picai_t2_pooling import read_csv
from scripts.run_picai_t2_selection import digest

D = 8
SEED = 20261212


def load_models(weights, device):
    old, new = resnet18(), efficientnet_b0()
    hashes = {}
    for model, name, prefix in (
        (old, "resnet18-f37072fd.pth", "f37072fd"),
        (new, "efficientnet_b0_rwightman-7f5810bc.pth", "7f5810bc"),
    ):
        path = weights / name
        sha = digest(path)
        if not sha.startswith(prefix):
            raise ValueError(f"{name}: official weight hash prefix mismatch")
        hashes[name] = sha
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval().to(device)
    old.fc = nn.Identity()
    new.classifier = nn.Identity()
    return (old, new), hashes


@torch.inference_mode()
def encode(models, volume, device):
    x, valid, levels = volume_inputs(volume)
    triplets = np.clip(np.asarray(levels)[:, None] + [-1, 0, 1], 0, len(x) - 1)
    images = F.interpolate(x[triplets], (224, 224), mode="bilinear", align_corners=False)
    images = (images.clamp(-3, 3) + 3) / 6
    images = (images - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    return [model(images.to(device)).mean(0).cpu().numpy() for model in models]


def coordinates(x, train):
    scaler = scale_fit(x[train])
    standardized = scale_transform(x, scaler)
    return PCA(n_components=D, svd_solver="full").fit(standardized[train]).transform(standardized)


def orthogonal_predict(source, target, x):
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b), full_matrices=False)
    return (x - a) @ (u @ vt) + b


def fit_probe(x, y):
    scaler = scale_fit(x)
    model = logistic(0.01).fit(scale_transform(x, scaler), y)
    return model, scaler


def predict(probe, x):
    model, scaler = probe
    return model.predict_proba(scale_transform(x, scaler))[:, 1]


def analyze(old, new, train, anchors, test, y):
    old = np.stack([coordinates(x, train) for x in old], axis=1)
    base = Alignment("GPA").fit(old[train])
    old = base.transform(old)
    heads = [fit_probe(old[train, j], y) for j in range(2)]
    original = np.stack([predict(h, old[test, j]) for j, h in enumerate(heads)], axis=1)
    independent = coordinates(new, train)
    supervised = predict(fit_probe(independent[train], y), independent[test])
    rng = np.random.default_rng(SEED)
    methods = {k: [] for k in ("gpa_add", "pairwise_procrustes", "ridge")}
    draws = []
    for _ in range(20):
        paired = np.sort(rng.choice(anchors, 20, replace=False))
        draws.append(paired)
        new_space = coordinates(new, paired)
        target = old[paired]
        common = orthogonal_predict(new_space[paired], target.mean(axis=1), new_space[test])
        methods["gpa_add"].append(np.stack([predict(h, common) for h in heads], axis=1))
        for name in ("pairwise_procrustes", "ridge"):
            transfer = []
            for j, head in enumerate(heads):
                if name == "ridge":
                    mapped = (
                        Ridge(alpha=1.0)
                        .fit(new_space[paired], target[:, j])
                        .predict(new_space[test])
                    )
                else:
                    mapped = orthogonal_predict(new_space[paired], target[:, j], new_space[test])
                transfer.append(predict(head, mapped))
            methods[name].append(np.stack(transfer, axis=1))
    return dict(
        **{k: np.stack(v) for k, v in methods.items()},
        original=original[None],
        direct_supervised=supervised[None, :, None],
    ), draws


def summarize(methods, y, centers):
    counts = bootstrap_counts(y, centers, 5000, SEED)
    aucs, boot = {}, {}
    for key, scores in methods.items():
        by_head = np.array([[roc_auc_score(y, h) for h in repeat.T] for repeat in scores])
        aucs[key] = dict(mean=float(by_head.mean()), by_head=by_head.mean(0).tolist())
        boot[key] = np.mean(
            [weighted_rank_metrics(y, h, counts)[0] for repeat in scores for h in repeat.T], axis=0
        )
    contrasts = {
        f"gpa_add_minus_{k}": dict(
            difference=aucs["gpa_add"]["mean"] - aucs[k]["mean"],
            paired_95_ci=np.quantile(boot["gpa_add"] - boot[k], [0.025, 0.975]).tolist(),
        )
        for k in ("pairwise_procrustes", "ridge", "original")
    }
    return dict(auroc=aucs, contrasts=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "previous",
        "context",
        "holdout",
        "original-volumes",
        "test-volumes",
        "weights",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "features"
    cache.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    prior = read_csv(args.previous / "cohort.csv")
    train = [r for r in prior if r["split"] == "train"]
    anchors = [dict(case=r["case"], patient=r["patient"]) for r in prior if r["split"] == "val"]
    test = read_csv(args.holdout / "holdout_cohort.csv")
    groups = train + anchors + test
    if len({r["patient"] for r in groups}) != len(groups) or (
        len(train),
        len(anchors),
        len(test),
    ) != (180, 60, 196):
        raise ValueError("Unexpected or overlapping splits")
    models, hashes = load_models(args.weights, args.device)
    write_json(
        args.output / "protocol.json",
        dict(
            encoder_weights_sha256=hashes,
            alignment_dimension=D,
            anchors_per_fit=20,
            fits=20,
            seed=SEED,
            anchors_have_no_labels=True,
            prior_cohort_sha256=digest(args.previous / "cohort.csv"),
            test_cohort_sha256=digest(args.holdout / "holdout_cohort.csv"),
            primary="GPA-ADD minus pairwise Procrustes",
        ),
    )
    resnet, efficient = [], []
    for i, row in enumerate(groups, 1):
        key = row["case"]
        path = cache / f"{key}.npz"
        if not path.exists():
            root = args.original_volumes if i <= len(train) + len(anchors) else args.test_volumes
            volume = sitk.ReadImage(str(root / f"{key}_t2w.mha"))
            a, b = encode(models, volume, args.device)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, resnet=a, efficient=b)
            temporary.replace(path)
        with np.load(path, allow_pickle=False) as data:
            resnet.append(data["resnet"])
            efficient.append(data["efficient"])
        if i % 50 == 0 or i == len(groups):
            print(f"Same-image features ready for {i}/{len(groups)}", flush=True)
    provic = []
    for row in train:
        with np.load(args.context / "features" / f"{row['case']}.npz", allow_pickle=False) as data:
            provic.append(data["context"])
    # The validation cohort already has paired ProViCNet triplet representations.
    for row in anchors:
        with np.load(
            args.context.parent
            / "picai_t2_operating_budget"
            / "validation_features"
            / f"{row['case']}.npz",
            allow_pickle=False,
        ) as data:
            provic.append(data["features"][1])
    for row in test:
        with np.load(
            args.holdout / "test_features" / f"{row['case']}.npz", allow_pickle=False
        ) as data:
            provic.append(data["features"][1])
    with threadpool_limits(limits=2):
        methods, selected = analyze(
            (np.stack(provic), np.stack(resnet)),
            np.stack(efficient),
            np.arange(len(train)),
            np.arange(len(train), len(train) + len(anchors)),
            np.arange(len(train) + len(anchors), len(groups)),
            np.array([int(r["label"]) for r in train]),
        )
        result = summarize(
            methods, np.array([int(r["label"]) for r in test]), [r["center"] for r in test]
        )
    write_csv(
        args.output / "anchor_draws.csv",
        [
            dict(repeat=i, cases=" ".join(groups[j]["case"] for j in draw))
            for i, draw in enumerate(selected, 1)
        ],
    )
    write_csv(args.output / "test_cohort.csv", test)
    np.savez_compressed(args.output / "test_predictions.npz", **methods)
    write_json(
        args.output / "summary.json",
        dict(test_patients=len(test), positive=sum(int(r["label"]) for r in test), **result),
    )


if __name__ == "__main__":
    main()
