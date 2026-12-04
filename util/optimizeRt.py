import torch
import torch.nn
import torch.optim as optim
from util.lie import So3to_so3
from util.tool import depth2Pcl, laplace_cov_pose_gn, sample_pose_laplace_right


def _ICPBatchMasked(PclGT, PclPre, valid_mask):
    """Masked equivalent of ICPBatch: one Kabsch/ICP pose per image."""
    weights = valid_mask.unsqueeze(-1)
    counts = valid_mask.sum(dim=1)
    denom = counts.clamp_min(1).to(PclGT.dtype).view(-1, 1, 1)

    # torch.where is required here: inf * 0 would otherwise leave NaNs in H.
    PclGTValid = torch.where(weights, PclGT, torch.zeros_like(PclGT))
    PclPreValid = torch.where(weights, PclPre, torch.zeros_like(PclPre))
    meanGT = PclGTValid.sum(dim=1, keepdim=True) / denom
    meanPre = PclPreValid.sum(dim=1, keepdim=True) / denom
    centeredGT = torch.where(weights, PclGT - meanGT, torch.zeros_like(PclGT))
    centeredPre = torch.where(weights, PclPre - meanPre, torch.zeros_like(PclPre))

    H = centeredPre.transpose(1, 2).bmm(centeredGT)
    U, S, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-2, -1)

    # Enforce det(R)=+1 instead of allowing a reflected solution.
    correction = (
        torch.eye(3, device=PclGT.device, dtype=PclGT.dtype).unsqueeze(0).repeat(PclGT.shape[0], 1, 1)
    )
    correction[:, -1, -1] = torch.where(
        torch.det(V.bmm(U.transpose(-2, -1))) < 0,
        -torch.ones(PclGT.shape[0], device=PclGT.device, dtype=PclGT.dtype),
        torch.ones(PclGT.shape[0], device=PclGT.device, dtype=PclGT.dtype),
    )
    Rs = V.bmm(correction).bmm(U.transpose(-2, -1))
    ts = meanGT.squeeze(1) - Rs.bmm(meanPre.transpose(1, 2)).squeeze(-1)

    pose_valid = (counts >= 3) & torch.isfinite(S).all(dim=1) & (S.sum(dim=1) > 1e-8)
    return Rs, ts, pose_valid


def optimize3DTransformMasked(
    PclGT, PclPre, valid_mask, Rs_init, ts_init, num_iterations=60, learning_rate=1e-1
):
    """Refine one shared pose per image in Lie algebra using all valid points.

    The dense point loss is evaluated exactly from sufficient statistics. This
    preserves the full-cloud objective while avoiding 60 full-resolution point
    transforms and 60 host/device synchronizations per training step.
    """
    K = Rs_init.shape[0]
    device = PclGT.device
    log_Rs = So3to_so3(Rs_init).clone().detach().requires_grad_(True)
    ts = ts_init.clone().detach().requires_grad_(True)

    weights = valid_mask.unsqueeze(-1)
    counts = valid_mask.sum(dim=1).to(PclGT.dtype)
    denom = counts.clamp_min(1).view(-1, 1, 1)
    meanGT = torch.where(weights, PclGT, torch.zeros_like(PclGT)).sum(dim=1, keepdim=True) / denom
    meanPre = torch.where(weights, PclPre, torch.zeros_like(PclPre)).sum(dim=1, keepdim=True) / denom
    centeredGT = torch.where(weights, PclGT - meanGT, torch.zeros_like(PclGT))
    centeredPre = torch.where(weights, PclPre - meanPre, torch.zeros_like(PclPre))
    cross_covariance = centeredPre.transpose(1, 2).bmm(centeredGT)
    centeredGTNorm = centeredGT.square().sum(dim=(1, 2))
    centeredPreNorm = centeredPre.square().sum(dim=(1, 2))

    optimizer = torch.optim.AdamW([log_Rs, ts], lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=0, last_epoch=-1
    )
    loss_denom = counts.sum().clamp_min(1) * 3
    loss_history = []
    log_Rs_history = []
    ts_history = []

    for _ in range(num_iterations):
        optimizer.zero_grad(set_to_none=True)
        zeros = torch.zeros(K, device=device, dtype=PclGT.dtype)
        Rs = torch.matrix_exp(
            torch.stack(
                [
                    torch.stack([zeros, -log_Rs[:, 2], log_Rs[:, 1]], dim=1),
                    torch.stack([log_Rs[:, 2], zeros, -log_Rs[:, 0]], dim=1),
                    torch.stack([-log_Rs[:, 1], log_Rs[:, 0], zeros], dim=1),
                ],
                dim=1,
            )
        )
        cross_term = torch.einsum("bij,bji->b", Rs, cross_covariance)
        meanResidual = Rs.bmm(meanPre.transpose(1, 2)).squeeze(-1) + ts - meanGT.squeeze(1)
        lossPerImage = (
            centeredPreNorm + centeredGTNorm - 2 * cross_term + counts * meanResidual.square().sum(dim=1)
        )
        loss = lossPerImage.sum() / loss_denom

        loss_history.append(loss.detach())
        log_Rs_history.append(log_Rs.detach().clone())
        ts_history.append(ts.detach().clone())

        loss.backward()
        optimizer.step()
        scheduler.step()

    best_idx = torch.stack(loss_history).argmin()
    log_Rs_optimized = torch.stack(log_Rs_history)[best_idx]
    ts_optimized = torch.stack(ts_history)[best_idx]
    zeros = torch.zeros(K, device=device, dtype=PclGT.dtype)
    Rs_optimized = torch.matrix_exp(
        torch.stack(
            [
                torch.stack([zeros, -log_Rs_optimized[:, 2], log_Rs_optimized[:, 1]], dim=1),
                torch.stack([log_Rs_optimized[:, 2], zeros, -log_Rs_optimized[:, 0]], dim=1),
                torch.stack([-log_Rs_optimized[:, 1], log_Rs_optimized[:, 0], zeros], dim=1),
            ],
            dim=1,
        )
    )
    return Rs_optimized, ts_optimized


def Optimize3DtransformRt(
    dataset, idxs, epoch, PclPre, depthGT, entitys, intrinsics, config, RsLast=None, tsLast=None, val=False
):
    """
    Align each image's complete valid point cloud to GT once.

    Segmentation IDs are intentionally not used: every object in one image shares
    the same rigid pose. As in the original implementation, ICP initializes the
    pose at epoch zero and Lie-algebra optimization refines it afterward.
    """
    del entitys, val

    with torch.no_grad():
        N, _, H, W = depthGT.shape
        PclGT = depth2Pcl(depthGT, intrinsics)
        PclGTFlat = PclGT.permute(0, 2, 3, 1).reshape(N, -1, 3)
        PclPreFlat = PclPre.permute(0, 2, 3, 1).reshape(N, -1, 3)

        valid_mask = (
            torch.isfinite(depthGT[:, 0]).view(N, -1)
            & (depthGT[:, 0].view(N, -1) >= 1e-2)
            & torch.isfinite(PclGTFlat).all(dim=-1)
            & torch.isfinite(PclPreFlat).all(dim=-1)
        )
        # Sanitize invalid values before the Lie optimization; masking inf after
        # a matrix multiplication can otherwise produce NaN gradients.
        PclGTSafe = torch.where(valid_mask.unsqueeze(-1), PclGTFlat, torch.zeros_like(PclGTFlat))
        PclPreSafe = torch.where(valid_mask.unsqueeze(-1), PclPreFlat, torch.zeros_like(PclPreFlat))

        RsICP, tsICP, pose_valid = _ICPBatchMasked(PclGTSafe, PclPreSafe, valid_mask)
        valid_mask = valid_mask & pose_valid.unsqueeze(1)

        if not pose_valid.any():
            print("no valid point cloud")
            return None, None

        if epoch == 0 or RsLast is None or tsLast is None:
            Rs_init, ts_init = RsICP, tsICP
        else:
            Rs_init = RsLast[:, 0].clone()
            ts_init = tsLast[:, 0].clone()
            cached_pose_valid = Rs_init.abs().sum(dim=(1, 2)) > 1e-6
            Rs_init = torch.where(cached_pose_valid[:, None, None], Rs_init, RsICP)
            ts_init = torch.where(cached_pose_valid[:, None], ts_init, tsICP)

        with torch.enable_grad():
            Rs_used, ts_used = optimize3DTransformMasked(
                PclGTSafe, PclPreSafe, valid_mask, Rs_init, ts_init, num_iterations=60, learning_rate=1e-1
            )

        if config.train.laplace_sampling:
            sampledRs, sampledTs = Rs_used.clone(), ts_used.clone()
            for i in range(N):
                if not pose_valid[i]:
                    continue
                mask_i = valid_mask[i]
                Sigma = laplace_cov_pose_gn(
                    PclGTSafe[i, mask_i].unsqueeze(0),
                    PclPreSafe[i, mask_i].unsqueeze(0),
                    Rs_used[i : i + 1],
                    ts_used[i : i + 1],
                    sigma=1.0,
                    damping=1e-4,
                )
                R_samp, t_samp, _ = sample_pose_laplace_right(
                    Rs_used[i : i + 1], ts_used[i : i + 1], Sigma, num_samples=1
                )
                sampledRs[i], sampledTs[i] = R_samp[0, 0], t_samp[0, 0]
            Rs_used, ts_used = sampledRs, sampledTs

        # Keep one shared pose in slot zero; remaining legacy per-object slots stay zero.
        cachedRs = torch.zeros(N, config.train.pose_slots, 3, 3, dtype=Rs_used.dtype)
        cachedTs = torch.zeros(N, config.train.pose_slots, 3, dtype=ts_used.dtype)
        cachedRs[:, 0] = (Rs_used * pose_valid[:, None, None]).cpu()
        cachedTs[:, 0] = (ts_used * pose_valid[:, None]).cpu()
        for i in range(N):
            dataset.updateRT(idxs[i], cachedRs[i], cachedTs[i])

        # Broadcast the one image-level pose to every valid pixel. Invalid pixels
        # remain zero so RtInvariantLoss excludes them from the loss.
        valid_float = valid_mask.to(PclPre.dtype)
        R2Ds = Rs_used[:, None] * valid_float[:, :, None, None]
        t2Ds = ts_used[:, None] * valid_float[:, :, None]

    return R2Ds, t2Ds  # [N, H*W, 3, 3], [N, H*W, 3]
