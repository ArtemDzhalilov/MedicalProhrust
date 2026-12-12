"""Content-addressed reuse of identical unsupervised fits across OOF/control jobs."""

import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import torch

from .alignment import Alignment
from .data import ROOT, sha256, write_json


def cached_alignment(x, options, directory=None):
    """Only unlabeled input values/options identify a cache entry; never diagnoses."""
    directory = Path(directory or ROOT / "outputs/experiments/alignment_cache")
    directory.mkdir(parents=True, exist_ok=True)
    settings = dict(options)
    rescale = settings.pop("gcpa_rescale", False)
    array = np.ascontiguousarray(x)
    source = {
        "input_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "input_shape": list(array.shape),
        "input_dtype": str(array.dtype),
        "settings": settings,
        "alignment_code_sha256": sha256(Path(__file__).with_name("alignment.py")),
        "cache_code_sha256": sha256(__file__),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    target, meta = directory / f"{key}.joblib", directory / f"{key}.json"
    with (directory / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if meta.exists():
            info = json.loads(meta.read_text())
            if info["source"] != source or info["checkpoint_sha256"] != sha256(target):
                raise ValueError("Unsupervised alignment cache changed")
            alignment = joblib.load(target)
        else:
            alignment = Alignment(**settings).fit(array)
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            joblib.dump(alignment, temporary, compress=3)
            temporary.replace(target)
            write_json(
                meta, {"source": source, "checkpoint_sha256": sha256(target), "labels_used": False}
            )
    if rescale:
        alignment = copy.deepcopy(alignment)
        alignment.gcpa_rescale = True
        alignment.diagnostics["gcpa_rescale"] = True
    return alignment
