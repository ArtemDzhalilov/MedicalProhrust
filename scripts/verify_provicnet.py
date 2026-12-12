"""Offline checkpoint and real-patient feature smoke test (not clinical validation)."""

import argparse
import hashlib
import json
import socket
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from medicalprohrust.models import load_provicnet_encoders
from medicalprohrust.models.provicnet import DEFAULT_WEIGHTS_DIR

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def offline():
    original = socket.socket.connect

    def reject(*args, **kwargs):
        raise RuntimeError("Network access attempted during offline model verification")

    socket.socket.connect = reject
    try:
        yield
    finally:
        socket.socket.connect = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument(
        "--patient", type=Path, default=ROOT / "data/processed/picai/patients/10000_1000000.npz"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "device": args.device,
        "input_mode": "repeat_2d",
        "patient": args.patient.name,
        "scope": "One patient, five slices per sequence; not a clinical performance evaluation",
        "network_connections_blocked": True,
        "models": {},
    }
    saved = {}
    backbone_hashes = []
    with offline():
        models = load_provicnet_encoders(weights_dir=args.weights_dir, device=args.device)
        for sequence, model in models.items():
            digest = hashlib.sha256()
            for key, value in sorted(model.backbone.state_dict().items()):
                digest.update(key.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            backbone_hashes.append(digest.hexdigest())
            features = model.encode_patient(args.patient, mode="repeat_2d", return_slices=True)
            if features.shape != (5, 384) or not features.isfinite().all():
                raise RuntimeError(f"Invalid features for {sequence}")
            if model.training or any(p.requires_grad for p in model.parameters()):
                raise RuntimeError("Expected frozen evaluation encoders")
            saved[sequence] = features.cpu().numpy()
            report["models"][sequence] = {
                **model.load_report,
                "backbone_sha256": digest.hexdigest(),
                "slice_features_shape": list(features.shape),
                "patient_embedding_shape": list(features.mean(0).shape),
                "finite": True,
                "frozen": True,
            }
            print(f"{sequence}: strict loading, frozen, finite {list(features.shape)}", flush=True)
    if len(set(backbone_hashes)) != 3:
        raise RuntimeError("Expected three independently specialized backbones")
    report["distinct_backbone_weights"] = True
    output = ROOT / "outputs/provicnet_smoke_features.npz"
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **saved)
    report["features_file"] = str(output.relative_to(ROOT))
    report["verified"] = True
    destination = args.weights_dir / "verification_report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
