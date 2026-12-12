"""Image-only normalization for sparse 2D and genuine consecutive-slice inputs.

The original model uses prostate-mask normalization. This adapter deliberately
uses only valid image pixels and no anatomy/cancer annotations: it is a changed
inference protocol, not a reproduction of the original clinical preprocessing.
"""

import numpy as np
import torch
import torch.nn.functional as F


class ProViCNetPreprocessor:
    """Normalize one patient/sequence bag and resize to the checkpoint input size.

    Statistics are calculated within this bag's geometric support, independently
    for each sequence. No cohort-level statistics or diagnostic labels are used.
    """

    def __init__(self, image_size=448, eps=1e-6):
        if image_size != 448:
            raise ValueError("Published ProViCNet inference uses image_size=448")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.image_size = image_size
        self.eps = eps

    def _normalize(self, images, valid):
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images.copy())
        images = torch.as_tensor(images).to(dtype=torch.float32)
        if valid is None:
            valid = torch.ones_like(images, dtype=torch.bool)
        else:
            if isinstance(valid, np.ndarray):
                valid = torch.from_numpy(valid.copy())
            valid = torch.as_tensor(valid, device=images.device)
            if valid.shape != images.shape or not ((valid == 0) | (valid == 1)).all():
                raise ValueError("valid must be a same-shaped binary geometric-support mask")
            valid = valid.bool()
        if not torch.isfinite(images).all():
            raise ValueError("Images must be finite")
        if not valid.any():
            raise ValueError("No valid pixels")
        pixels = images[valid]
        mean = pixels.mean()
        std = pixels.std(correction=0)
        if std < self.eps:
            raise ValueError("Cannot normalize constant MRI input")
        normalized = torch.where(valid, (images - mean) / std.clamp_min(self.eps), 0.0)
        return normalized, valid

    def repeat_2d(self, slices, valid=None):
        """Return [N,3,448,448] by repeating each sparse slice, plus [N,448,448] masks.

        This is explicitly a 2D adaptation. Different sparse levels are NEVER
        presented as if they were physically adjacent input channels.
        """
        if len(slices.shape) != 3 or slices.shape[0] == 0:
            raise ValueError("Expected nonempty slices [N,H,W]")
        images, valid = self._normalize(slices, valid)
        images = F.interpolate(images[:, None], (448, 448), mode="bilinear", align_corners=False)
        masks = F.interpolate(valid[:, None].float(), (448, 448), mode="nearest")[:, 0].bool()
        return images.repeat(1, 3, 1, 1), masks

    def consecutive_triplets(self, triplets, *, slice_indices, valid=None):
        """Prepare real [N,3,H,W] triplets; require their original grid indices.

        slice_indices [N,3] must be integer consecutive indices on a common
        uniformly spaced grid. Do not use ordinal IDs of our five sparse levels.
        """
        if len(triplets.shape) != 4 or triplets.shape[1] != 3 or triplets.shape[0] == 0:
            raise ValueError("Expected genuine triplets [N,3,H,W]")
        indices = torch.as_tensor(slice_indices)
        if indices.shape != (triplets.shape[0], 3):
            raise ValueError("slice_indices must have shape [N,3]")
        if not torch.isfinite(indices).all() or not torch.equal(indices, indices.round()):
            raise ValueError("Original slice indices must be finite integers")
        if (indices < 0).any() or not (indices[:, 1:] - indices[:, :-1] == 1).all():
            raise ValueError("Sparse/nonconsecutive levels are not native ProViCNet triplets")
        images, valid = self._normalize(triplets, valid)
        images = F.interpolate(images, (448, 448), mode="bilinear", align_corners=False)
        masks = F.interpolate(valid[:, 1:2].float(), (448, 448), mode="nearest")[:, 0].bool()
        return images, masks
