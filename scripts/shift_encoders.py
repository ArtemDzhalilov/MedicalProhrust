import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from medicalprohrust.models.provicnet import ProViCNetEncoder, build_backbone, checkpoint_sha256

OUT = Path("outputs/shift_missing")
files = sorted(Path("outputs/picai_combined/volumes").glob("*/*_t2w.mha"))
assert len(files) == len({p.name.split("_")[0] for p in files}) == 235
meta = {
    r["patient_id"] + "_" + r["study_id"]: r
    for r in csv.DictReader(open("data/picai_metadata/marksheet.csv"))
}
torch.set_num_threads(4)
torch.manual_seed(198427)
net = build_backbone().eval()


def image(p):
    vol = sitk.GetArrayFromImage(sitk.ReadImage(str(p))).astype("float32")
    k = np.rint(np.linspace(0.1, 0.9, 5) * (len(vol) - 1)).astype(int)
    a = vol[np.clip(k[:, None] + np.arange(-1, 2), 0, len(vol) - 1)]
    a = (a - a[:, 1].mean()) / max(a[:, 1].std(), 1e-6)
    return torch.nn.functional.interpolate(
        torch.from_numpy(a), size=(224, 224), mode="bilinear", align_corners=False
    )


with torch.inference_mode():
    x = torch.stack([image(p) for p in files])
    for name in ["random", "dino", "provi"]:
        if name == "dino":
            path = Path("data/models/dinov2_vits14_reg4_pretrain.pth")
            assert (
                checkpoint_sha256(path)
                == "f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb"
            )
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        if name == "provi":
            net = ProViCNetEncoder("t2w").backbone.eval()
        result = []
        for i, b in enumerate(x.split(4)):
            v = net.forward_features(b.flatten(0, 1))["x_norm_patchtokens"].mean(1)
            result.append(v.reshape(len(b), 5, -1).mean(1).numpy())
            if i % 15 == 0:
                print(name, i, flush=True)
        rows = [meta[p.parent.name] for p in files]
        np.savez(
            OUT / (name + ".npz"),
            x=np.concatenate(result),
            site=[r["center"] for r in rows],
            y=[int(r["case_ISUP"]) >= 2 for r in rows],
        )
