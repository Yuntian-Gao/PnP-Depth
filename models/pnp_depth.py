from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from .dpt_vggt import DPTHead

DINOV2_REVISION = "9c7e3245797cf7be5b5729445a4af1272bd610df"


class DPT_DINOv2(nn.Module):
    def __init__(
        self,
        encoder="vitl",
        features=256,
        out_channels=[256, 512, 1024, 1024],
        use_clstoken=False,
        localhub=True,
        freeze_encoder=False,
    ):
        super(DPT_DINOv2, self).__init__()

        backbone = f"dinov2_{encoder}14"
        if localhub:
            repo = Path(torch.hub.get_dir()) / f"facebookresearch_dinov2_{DINOV2_REVISION}"
            if not (repo / "hubconf.py").is_file():
                raise FileNotFoundError(
                    f"DINOv2 is missing from {repo}. Follow the encoder setup in README.md."
                )
            self.pretrained = torch.hub.load(str(repo), backbone, source="local")
        else:
            self.pretrained = torch.hub.load(
                f"facebookresearch/dinov2:{DINOV2_REVISION}", backbone, trust_repo=True, skip_validation=True
            )
        self.freeze_encoder = freeze_encoder
        if self.freeze_encoder:
            self.pretrained.eval()
            for p in self.pretrained.parameters():
                p.requires_grad = False

        dim = self.pretrained.blocks[0].attn.qkv.in_features

        self.depth_head = DPTHead(
            dim, output_dim=3, features=features, out_channels=out_channels, use_clstoken=use_clstoken
        )

    def forward(self, x):
        assert ~torch.isnan(x).any()
        h, w = x.shape[-2:]

        if self.freeze_encoder:
            with torch.no_grad():
                features = self.pretrained.get_intermediate_layers(x, 4, return_class_token=True)
        else:
            features = self.pretrained.get_intermediate_layers(x, 4, return_class_token=True)

        assert not any(torch.isnan(feature).any() for _, feature in features)
        patch_h, patch_w = h // 14, w // 14

        PCL = self.depth_head(features, patch_h, patch_w, h, w).permute(0, 3, 1, 2)
        assert ~torch.isnan(PCL).any()
        PCL = F.interpolate(PCL, size=(h, w), mode="bilinear", align_corners=True)

        return PCL  # Nx3xHxW

    def get_features(self, x):
        return self.pretrained.get_intermediate_layers(x, 4, return_class_token=True)


class PnP_Depth(DPT_DINOv2, PyTorchModelHubMixin):
    def __init__(self, config):
        super().__init__(**config)
