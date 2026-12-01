#!/usr/bin/env python3
"""
Export a ResNet-50 appearance embedder for Ultralytics BoT-SORT ReID.
====================================================================

Why this wrapper instead of a plain torchvision model?
Ultralytics' ReID encoder feeds each player crop to the model as an RGB tensor
scaled to [0, 1] at 224x224 -- with **no** ImageNet mean/std normalization.
A stock ResNet-50 expects that normalization, so we bake it *inside* the model,
then also L2-normalize the 2048-d output so cosine matching behaves well.

Result: `reid_resnet50.torchscript`, which you point the tracker config at:

    model: reid_resnet50.torchscript

Run:
    python export_reid.py                 # ImageNet-pretrained ResNet-50 (default)
    python export_reid.py --weights none  # random weights (plumbing test only)
    python export_reid.py --state-dict my_reid_r50.pth   # your own ReID checkpoint

Notes
-----
* ImageNet weights download from PyTorch's servers on first run (needs internet).
* ImageNet features already discriminate appearance far better than the built-in
  `model: auto` (which reuses the YOLO detector's features). For the strongest
  same-kit discrimination you can later fine-tune / load a ReID-trained ResNet-50
  checkpoint via --state-dict.
"""

import argparse
import torch
import torch.nn as nn
import torchvision


class ReIDResNet50(nn.Module):
    """ResNet-50 backbone -> 2048-d L2-normalized embedding, ImageNet norm baked in."""

    def __init__(self, weights="imagenet"):
        super().__init__()
        if weights == "imagenet":
            w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        else:
            w = None
        m = torchvision.models.resnet50(weights=w)
        self.backbone = nn.Sequential(*list(m.children())[:-1])  # through avgpool -> (N,2048,1,1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):                       # x: (N,3,224,224), RGB in [0,1]
        x = (x - self.mean) / self.std
        f = self.backbone(x).flatten(1)         # (N,2048)
        return torch.nn.functional.normalize(f, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                    help="Backbone init. 'imagenet' downloads pretrained weights.")
    ap.add_argument("--state-dict", default=None,
                    help="Optional path to a ReID-trained ResNet-50 state_dict to load "
                         "(loaded with strict=False onto the backbone).")
    ap.add_argument("--out", default="reid_resnet50.torchscript")
    ap.add_argument("--imgsz", type=int, default=224, help="Square export size.")
    args = ap.parse_args()

    net = ReIDResNet50(weights=args.weights).eval()

    if args.state_dict:
        sd = torch.load(args.state_dict, map_location="cpu")
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        missing, unexpected = net.load_state_dict(sd, strict=False)
        print(f"[info] loaded state_dict (missing={len(missing)}, unexpected={len(unexpected)})")

    with torch.no_grad():
        example = torch.rand(1, 3, args.imgsz, args.imgsz)
        traced = torch.jit.trace(net, example)
        traced.save(args.out)
        emb = net(example)
    print(f"[done] wrote {args.out}   (embedding dim = {emb.shape[1]}, L2-normed)")
    print(f"       set  model: {args.out}  in your tracker YAML (see botsort_resnet50.yaml)")


if __name__ == "__main__":
    main()