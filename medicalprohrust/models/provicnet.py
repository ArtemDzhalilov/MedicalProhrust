"""Sequence-specific, frozen ProViCNet feature encoders with local-only loading.

Axial position-token construction is adapted from pimed/ProViCNet (MIT), revision
1b016ac90e4eb57f34114b33914f21ff079894f9. Copyright (c) 2025 pimed.
See licenses/ProViCNet-MIT.txt. DINOv2 inference code is vendored under Apache-2.0.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ._dinov2.vision_transformer import vit_small
from .preprocessing import ProViCNetPreprocessor

MANIFEST = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
CHECKPOINTS = {item["sequence"]: item for item in MANIFEST["checkpoints"]}
DEFAULT_WEIGHTS_DIR = Path(
    os.environ.get(
        "MEDICALPROHRUST_WEIGHTS_DIR",
        str(Path(__file__).resolve().parents[2] / "data/models/provicnet"),
    )
)
SEQUENCES = ("t2w", "hbv", "adc")


def canonical_sequence(sequence):
    sequence = {"t2": "t2w", "dwi": "hbv"}.get(sequence.lower(), sequence.lower())
    if sequence not in CHECKPOINTS:
        raise ValueError(f"Expected t2w, hbv/dwi or adc, got {sequence!r}")
    return sequence


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_backbone():
    """Match the original dinov2_vits14_reg hub construction without network I/O."""
    return vit_small(
        img_size=518,
        patch_size=14,
        init_values=1.0,
        ffn_layer="mlp",
        block_chunks=0,
        num_register_tokens=4,
        interpolate_antialias=True,
        interpolate_offset=0.0,
    )


class ProViCNetEncoder(nn.Module):
    """Load one published sequence checkpoint and expose patch/image features.

    forward: normalized [B,3,448,448] -> [B,384]. The three channels in native
    use are consecutive axial slices. Positions, if supplied, are [B,2] containing
    the original central plane index and original stack depth (not normalized).

    No segmentation or contrastive head is run. All encoder parameters are
    loaded strictly; only the known task-head prefixes are intentionally omitted.
    """

    embedding_dim = 384
    image_size = 448
    patch_size = 14

    def __init__(
        self,
        sequence,
        *,
        checkpoint=None,
        weights_dir=None,
        device="cpu",
        frozen=True,
        pooling="mean",
        verify_checksum=True,
    ):
        super().__init__()
        self.sequence = canonical_sequence(sequence)
        if checkpoint is not None and weights_dir is not None:
            raise ValueError("Specify checkpoint or weights_dir, not both")
        if pooling not in {"mean", "cls"}:
            raise ValueError("pooling must be mean or cls")
        spec = CHECKPOINTS[self.sequence]
        path = (
            Path(checkpoint)
            if checkpoint
            else Path(weights_dir or DEFAULT_WEIGHTS_DIR) / spec["filename"]
        )
        if not path.is_file():
            raise FileNotFoundError(f"{path}: run python -m scripts.download_provicnet first")
        if verify_checksum and (
            path.stat().st_size != spec["bytes"] or checkpoint_sha256(path) != spec["sha256"]
        ):
            raise ValueError(f"Checkpoint does not match the pinned {self.sequence} SHA256: {path}")
        self.backbone = build_backbone()
        self.axis_pos = nn.Linear(1, self.embedding_dim)
        self.axis_max = nn.Linear(1, self.embedding_dim)
        # weights_only prevents arbitrary checkpoint object deserialization.
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if "state_dict" in state:
            state = state["state_dict"]
        if state and all(k.startswith("module.") for k in state):
            state = {k.removeprefix("module."): v for k, v in state.items()}
        encoder_state = {
            k: v for k, v in state.items() if k.startswith(("backbone.", "axis_pos.", "axis_max."))
        }
        ignored = sorted(set(state) - set(encoder_state))
        if any(not k.startswith(("head.", "CL_Head.")) for k in ignored):
            raise ValueError("Unexpected checkpoint keys outside the encoder/task heads")
        self.load_state_dict(encoder_state, strict=True)
        self.checkpoint_path = path.resolve()
        self.checkpoint_sha256 = spec["sha256"] if verify_checksum else checkpoint_sha256(path)
        self.load_report = dict(
            loaded_encoder_keys=len(encoder_state),
            ignored_task_head_keys=len(ignored),
            strict_encoder_load=True,
            checkpoint_sha256=self.checkpoint_sha256,
        )
        self.pooling = pooling
        self.frozen = bool(frozen)
        self.requires_grad_(not self.frozen)
        self.to(device)
        self.train(False)
        self.preprocessor = ProViCNetPreprocessor()

    def train(self, mode=True):
        return super().train(False if getattr(self, "frozen", False) else mode)

    @property
    def device(self):
        return self.backbone.cls_token.device

    def forward_features(self, images, positions=None):
        """Return normalized CLS and patch tokens, with optional original axial tokens."""
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError("Expected normalized images [B,3,448,448]")
        if not images.is_floating_point() or not torch.isfinite(images).all():
            raise ValueError("Expected finite floating-point images")
        if positions is None:
            return self.backbone.forward_features(images)
        positions = torch.as_tensor(positions, device=images.device, dtype=images.dtype)
        if positions.shape != (images.shape[0], 2) or not torch.isfinite(positions).all():
            raise ValueError("positions must be finite [B,2] (central index, original depth)")
        if (positions[:, 0] < 0).any() or (positions[:, 1] <= positions[:, 0]).any():
            raise ValueError("Axial index must satisfy 0 <= index < original stack depth")
        # Preserve upstream token order: CLS, four registers, two axial tokens, patches.
        batch, _, width, height = images.shape
        tokens = self.backbone.patch_embed(images)
        tokens = torch.cat((self.backbone.cls_token.expand(batch, -1, -1), tokens), dim=1)
        tokens = tokens + self.backbone.interpolate_pos_encoding(tokens, width, height)
        tokens = torch.cat(
            (
                tokens[:, :1],
                self.backbone.register_tokens.expand(batch, -1, -1),
                self.axis_pos(positions[:, :1]).unsqueeze(1),
                self.axis_max(positions[:, 1:]).unsqueeze(1),
                tokens[:, 1:],
            ),
            dim=1,
        )
        for block in self.backbone.blocks:
            tokens = block(tokens)
        tokens = self.backbone.norm(tokens)
        return dict(
            x_norm_clstoken=tokens[:, 0],
            x_norm_regtokens=tokens[:, 1:5],
            x_norm_postokens=tokens[:, 5:7],
            x_norm_patchtokens=tokens[:, 7:],
        )

    def forward_tokens(self, images, positions=None):
        """Return patch features [B,1024,384] without a diagnostic head."""
        return self.forward_features(images, positions)["x_norm_patchtokens"]

    def forward(self, images, positions=None, valid=None):
        features = self.forward_features(images, positions)
        if self.pooling == "cls":
            return features["x_norm_clstoken"]
        tokens = features["x_norm_patchtokens"]
        if valid is None:
            return tokens.mean(dim=1)
        valid = torch.as_tensor(valid, device=tokens.device)
        if valid.shape != (images.shape[0], 448, 448):
            raise ValueError("valid must be the prepared [B,448,448] geometric support")
        weights = F.interpolate(valid[:, None].float(), (32, 32), mode="area").flatten(1)
        if (weights.sum(dim=1) <= 0).any():
            raise ValueError("Cannot pool an image with no valid patches")
        return (tokens * weights[:, :, None]).sum(dim=1) / weights.sum(dim=1, keepdim=True)

    @torch.inference_mode()
    def encode_slices(self, slices, *, mode, valid=None, positions=None, batch_size=1):
        """Encode sparse [N,H,W] slices as explicitly repeated-channel 2D inputs."""
        if mode != "repeat_2d":
            raise ValueError(
                'Sparse slices require explicit mode="repeat_2d"; use preprocessor.consecutive_triplets for native inputs'
            )
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        images, masks = self.preprocessor.repeat_2d(slices, valid)
        if positions is not None:
            positions = torch.as_tensor(positions)
            if positions.shape != (len(images), 2):
                raise ValueError("positions must match the number of slices")
        features = []
        for start in range(0, len(images), batch_size):
            stop = start + batch_size
            pos = None if positions is None else positions[start:stop].to(self.device)
            features.append(
                self(
                    images[start:stop].to(self.device), pos, valid=masks[start:stop].to(self.device)
                )
            )
        return torch.cat(features)

    @torch.inference_mode()
    def encode_patient(
        self,
        npz_path,
        *,
        mode,
        receipt_path=None,
        use_positions=True,
        batch_size=1,
        return_slices=False,
    ):
        """Read our compact patient NPZ; return [384] or [5,384]. No labels are read.

        use_positions=True reads only acquisition geometry from its receipt. Set
        False for the explicit no-axial-token ablation, or supply a receipt path.
        """
        npz_path = Path(npz_path)
        with np.load(npz_path, allow_pickle=False) as data:
            arrays, valid = data["images"], data["valid"]
        if arrays.ndim != 4 or arrays.shape[0] != 3 or valid.shape != arrays.shape:
            raise ValueError("Expected a compact PI-CAI NPZ [3,S,H,W] with same-shaped valid masks")
        index = SEQUENCES.index(self.sequence)
        positions = None
        if use_positions:
            receipt_path = (
                Path(receipt_path)
                if receipt_path
                else npz_path.parent.parent / "receipts" / (npz_path.stem + ".json")
            )
            grid = json.loads(receipt_path.read_text())["output_grid"]
            levels = grid["t2_z_indices"]
            if len(levels) != arrays.shape[1]:
                raise ValueError("Receipt levels do not match compact slices")
            positions = torch.tensor([[z, grid["size"][2]] for z in levels], dtype=torch.float32)
        features = self.encode_slices(
            arrays[index], mode=mode, valid=valid[index], positions=positions, batch_size=batch_size
        )
        return features if return_slices else features.mean(dim=0)


class ProViCNetT2WEncoder(ProViCNetEncoder):
    def __init__(self, **kwargs):
        super().__init__("t2w", **kwargs)


class ProViCNetDWIEncoder(ProViCNetEncoder):
    def __init__(self, **kwargs):
        super().__init__("hbv", **kwargs)


class ProViCNetADCEncoder(ProViCNetEncoder):
    def __init__(self, **kwargs):
        super().__init__("adc", **kwargs)


def load_provicnet_encoders(*, weights_dir=None, device="cpu", **kwargs):
    """Return independently loaded t2w/hbv/adc encoders; never download implicitly."""
    return {
        sequence: ProViCNetEncoder(sequence, weights_dir=weights_dir, device=device, **kwargs)
        for sequence in SEQUENCES
    }
