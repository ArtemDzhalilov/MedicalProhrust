"""Optional feature precomputation while gcpa_train_cache downloads the train split."""

import json
import time

import numpy as np
import torch

from medicalprohrust.experiments import features as f
from scripts.gcpa_train_cache import BASE, cohort


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(device)
    models = f.load_provicnet_encoders(device=device)
    protocol = f.stable_hash(f.extraction_protocol(device, 5))
    cache = BASE / "features/patients"
    cache.mkdir(parents=True, exist_ok=True)
    todo = {r["patient_id"] + "_" + r["study_id"] for r in cohort()[0]}
    while todo and not (BASE / "features/extract.lock").exists():
        ready = sorted(todo & {p.stem for p in (BASE / "images/receipts").glob("*.json")})
        if not ready:
            time.sleep(3)
        for key in ready:
            if (BASE / "features/extract.lock").exists():
                return
            receipt = BASE / "images/receipts" / f"{key}.json"
            row = {k: str(v) for k, v in json.loads(receipt.read_text())["manifest"].items()}
            image = f.ROOT / row["npz_path"]
            signature = f.patient_signature(protocol, row, image, receipt)
            path = cache / f"{key}.npz"
            if f.read_cached_patient(path, signature) is None:
                f.atomic_npz(
                    path,
                    signature=np.array(signature),
                    **f.extract_patient(models, image, receipt, 5),
                )
            todo.remove(key)
            if len(todo) % 50 == 0:
                print("remaining", len(todo))


if __name__ == "__main__":
    main()
