"""Remove explicitly superseded BUS-CoT images only after PI-CAI verification."""

import argparse
import json
import shutil

from scripts.prepare_picai import METADATA, OUTPUT, ROOT, write_json


def tree_bytes(path):
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute", action="store_true", help="Actually remove authorized replaced data"
    )
    args = parser.parse_args()
    verification = json.loads((OUTPUT / "verification_report.json").read_text())
    preparation = json.loads((OUTPUT / "preparation_report.json").read_text())
    if not verification["passed"] or verification["patients"] != 1476:
        raise RuntimeError("Complete verified replacement required before cleanup")
    if not preparation["full_run"] or preparation["failures"]:
        raise RuntimeError("Preparation is incomplete")
    targets = [
        ROOT / p
        for p in [
            "data/downloads/BUSCoT.zip",
            "data/downloads/BUSCoT.zip.partial",
            "data/downloads/download_state.json",
            "data/downloads/verified.json",
            "data/downloads/figshare_release.json",
            "data/raw/buscot",
            "data/processed/buscot",
            "outputs/buscot_qa",
            "data/picai_metadata/labels_tree.json",
            "data/picai_metadata/fold0_tail.bin",
        ]
    ]
    for path in targets:
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise RuntimeError(f"Unsafe cleanup path: {path}")
    inventory = [
        dict(path=str(p.relative_to(ROOT)), bytes=tree_bytes(p)) for p in targets if p.exists()
    ]
    before = tree_bytes(ROOT / "data") + tree_bytes(ROOT / "outputs")
    if args.execute:
        history = ROOT / "data/provenance/buscot"
        history.mkdir(parents=True, exist_ok=True)
        for name in [
            "preparation_report.json",
            "verification_report.json",
            "image_type_qc_report.json",
        ]:
            source = ROOT / "data/processed/buscot" / name
            if source.exists():
                shutil.copy2(source, history / name)
        for name in ["figshare_release.json", "verified.json"]:
            source = ROOT / "data/downloads" / name
            if source.exists():
                shutil.copy2(source, history / name)
        for path in targets:
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
        # Interrupted runs may leave temporary sources; never remove current active work.
        if any((METADATA / "temporary").iterdir()):
            raise RuntimeError("Unexpected temporary sources; investigate before removing")
    after = tree_bytes(ROOT / "data") + tree_bytes(ROOT / "outputs")
    report = dict(
        executed=args.execute,
        targets=inventory,
        bytes_before=before,
        bytes_after=after,
        net_bytes_freed=before - after,
        retained="PI-CAI compact arrays, provenance, small reports, preparation code",
    )
    if args.execute:
        write_json(OUTPUT / "cleanup_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
