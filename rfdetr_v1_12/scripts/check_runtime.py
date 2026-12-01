#!/usr/bin/env python3
"""
Check RF-DETR 1.12 Nano and Large inference without downloading pretrained weights.
"""

from __future__ import annotations

import argparse
import gc
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from PIL import Image

from rfdetr_v1_12_pipeline.config import WORKSPACE_ROOT
from rfdetr_v1_12_pipeline.rfdetr import (
    _model_class,
    configure_caches,
    installed_rfdetr_version,
)


def main() -> None:
    """
    Exercise native predictions at the two notebook resolutions on a chosen device.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    configure_caches(WORKSPACE_ROOT)
    print(f"RF-DETR {installed_rfdetr_version()} on {args.device}", flush=True)
    torch.set_num_threads(4)
    for size, resolution in (("nano", 640), ("large", 704)):
        model = _model_class(size)(
            device=args.device,
            pretrain_weights=None,
            resolution=resolution,
            num_classes=1,
            compile=False,
        )
        with torch.inference_mode():
            detections = model.predict(
                Image.new("RGB", (resolution, resolution)),
                threshold=0.99,
                include_source_image=False,
            )
        if detections.xyxy.ndim != 2 or detections.xyxy.shape[1] != 4:
            raise RuntimeError(f"Unexpected {size} prediction geometry")
        print(f"{size}: {resolution} x {resolution} prediction passed", flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
