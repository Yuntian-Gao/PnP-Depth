import torch
from torch import nn
from util.tool import depth2Pcl


class RtInvariantLoss(nn.Module):
    def forward(self, PclPre, R2Ds, t2Ds, depthGT, intrinsics):
        """Mean absolute XYZ error over pixels with a valid fitted pose."""
        target = depth2Pcl(depthGT, intrinsics).permute(0, 2, 3, 1).reshape(-1, 3)
        points = PclPre.permute(0, 2, 3, 1).reshape(-1, 3, 1)
        rotations = R2Ds.detach().view(-1, 3, 3)
        aligned = torch.bmm(rotations, points).squeeze(2) + t2Ds.detach().view(-1, 3)
        valid = rotations.abs().sum(dim=[1, 2]) > 1e-6
        return torch.abs(aligned[valid] - target[valid]).mean()
