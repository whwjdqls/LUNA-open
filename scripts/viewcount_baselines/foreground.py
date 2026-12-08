"""Reproduce the released ARG foreground composite before either image branch."""
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path("/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207")
MATCHED = ROOT / "matched_foreground"

def white_foreground(batch):
    mask = batch["masks"]
    high = batch["hr_images"]
    up = F.interpolate(mask.flatten(0, 1), size=high.shape[-2:], mode="bilinear",
                       align_corners=False).reshape(*mask.shape[:2], 1, *high.shape[-2:])
    batch["images"] = batch["images"] * mask + (1 - mask)
    batch["hr_images"] = high * up + (1 - up)
    return batch

def matched_collator(collate):
    def masked(samples):
        batch = white_foreground(collate(samples))
        # Audit the high-resolution body input against the tensor passed to LHM.
        for b, sample in enumerate(samples):
            for k in torch.where(batch["input_view_mask"][b])[0].tolist():
                src = Path(sample["image_paths"][k])
                outfit = src.parents[2].relative_to(Path("/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-view-count-20261202-v1/inputs"))
                ref = torch.load(MATCHED / "prep" / outfit / f"body{k}.pt", map_location="cpu", weights_only=True)
                torch.testing.assert_close(batch["hr_images"][b, k], ref, atol=1e-6, rtol=0)
        return batch
    return masked
