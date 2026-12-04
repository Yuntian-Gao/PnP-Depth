"""Recover camera depth from entity-wise point maps using EPnP."""

import math

import cv2
import numpy as np
import torch

from .lie import SE3_to_se3_batch, se3_to_SE3_batch
from .tool import assignUniqueIdForSingleChannel, sparseMask


def remap_entity_ids_for_mask_robustness(entitys, keep_ratio, seed=42, batch_idx=0):
    """Keep a seeded subset of foreground IDs per image and merge the remaining IDs into it."""
    keep_ratio = float(keep_ratio)
    if (not math.isfinite(keep_ratio)) or not (0.0 < keep_ratio <= 1.0):
        raise ValueError(f"maskRobustnessKeepIdRatio should be in (0, 1], got {keep_ratio}")
    if keep_ratio == 1.0:
        return entitys

    remapped_entitys = entitys.clone()
    base_seed = int(seed)

    for sample_idx in range(remapped_entitys.shape[0]):
        flat_entity = remapped_entitys[sample_idx].reshape(-1)
        valid_ids = torch.unique(flat_entity)
        valid_ids = valid_ids[valid_ids != 0]
        valid_id_num = int(valid_ids.numel())
        if valid_id_num <= 1:
            continue

        keep_id_num = max(1, math.ceil(valid_id_num * keep_ratio))
        if keep_id_num >= valid_id_num:
            continue

        generator = torch.Generator()
        generator.manual_seed(base_seed + batch_idx * remapped_entitys.shape[0] + sample_idx)

        valid_ids_cpu = valid_ids.detach().cpu()
        perm = torch.randperm(valid_id_num, generator=generator)
        kept_ids = valid_ids_cpu[perm[:keep_id_num]]
        dropped_ids = valid_ids_cpu[perm[keep_id_num:]]
        target_indices = torch.randint(0, keep_id_num, (dropped_ids.numel(),), generator=generator)
        target_ids = kept_ids[target_indices]

        for source_id, target_id in zip(dropped_ids.tolist(), target_ids.tolist()):
            source = torch.tensor(source_id, device=flat_entity.device, dtype=flat_entity.dtype)
            target = torch.tensor(target_id, device=flat_entity.device, dtype=flat_entity.dtype)
            flat_entity[flat_entity == source] = target

    return remapped_entitys


def generatePclandPixelIdx(mask: torch.Tensor, pclPre: torch.Tensor, N, H, W, M) -> torch.Tensor:
    """Gather M sampled XYZ points and their (x, y) pixel coordinates per entity."""

    device = mask.device

    y_coords, x_coords = torch.meshgrid(
        torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij"
    )
    coord_table = torch.stack([x_coords, y_coords], dim=-1).flatten(0, 1)  # [HW, 2]
    coord_table = coord_table.unsqueeze(0).repeat(N, 1, 1).view(-1, 2)  # [NHW,2]

    true_indices = mask.nonzero(as_tuple=False)  # [NHW, K] -> [num_true, 2]

    sorted_indices = true_indices[true_indices[:, 1].argsort()]

    K = mask.shape[1]

    entity_pixel_indices = sorted_indices[:, 0].reshape(K, M)  # [K, M]

    entityPclPre = pclPre[entity_pixel_indices]  # [K, M, 3]
    coord_table = coord_table[entity_pixel_indices]  # [K, M, 2]

    return entityPclPre, coord_table


def batch_epnp(
    world_points,
    pixel_points,
    camera_matrix,
):
    """Solve one OpenCV EPnP pose per entity. Failed solves retain identity rotation and zero translation."""
    device = world_points.device
    dtype = world_points.dtype
    B = world_points.shape[0]

    world_np = world_points.cpu().numpy().astype(np.float32)
    pixel_np = pixel_points.cpu().numpy().astype(np.float32)
    camera_np = camera_matrix.cpu().numpy().astype(np.float32)

    rotations = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(B, 1, 1)
    translations = torch.zeros(B, 3, device=device, dtype=dtype)

    for i in range(B):
        obj_pts = world_np[i]
        img_pts = pixel_np[i]
        if camera_np.ndim == 2:
            K = camera_np
        else:
            K = camera_np[i]

        try:
            success, rvec, tvec = cv2.solvePnP(
                objectPoints=obj_pts,
                imagePoints=img_pts,
                cameraMatrix=K,
                distCoeffs=None,
                flags=cv2.SOLVEPNP_EPNP,
            )
        except cv2.error:
            success = False
            rvec = None
            tvec = None

        if (not success) or rvec is None or tvec is None:
            continue

        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3)
        if not (np.isfinite(R).all() and np.isfinite(t).all()):
            continue

        rotations[i] = torch.from_numpy(R).to(device=device, dtype=dtype)
        translations[i] = torch.from_numpy(t).to(device=device, dtype=dtype)

    return rotations, translations


def refine_poses(points, pixels, cameras, rotations, translations):
    """Refine each EPnP pose with the original pixel reprojection objective."""
    points = points.clone().detach()
    xi = SE3_to_se3_batch(rotations, translations).clone().detach().requires_grad_(True)
    optimizer = torch.optim.AdamW([xi], lr=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)
    best_error = 1e10
    best_xi = xi.detach().clone()
    for _ in range(200):
        optimizer.zero_grad()
        R, t = se3_to_SE3_batch(xi)
        xyz = R.bmm(points.transpose(1, 2)).transpose(1, 2) + t.unsqueeze(1)
        uvz = cameras.bmm(xyz.transpose(1, 2)).transpose(1, 2)
        uv = uvz[:, :, :2] / uvz[:, :, 2].unsqueeze(-1)
        error = torch.norm(uv - pixels, dim=-1).mean()
        if error < best_error:
            best_error = error.detach()
            best_xi = xi.detach().clone()
        error.backward()
        optimizer.step()
        schedule.step()
    return se3_to_SE3_batch(best_xi)


def pnp_depth(points, entities, intrinsics, settings):
    """Apply the estimated pose to each entity and return its camera-space Z."""
    n, _, h, w = points.shape
    xyz = points.permute(0, 2, 3, 1).reshape(-1, 3)
    ids = assignUniqueIdForSingleChannel(entities).reshape(-1)
    labels, counts = torch.unique(ids, return_counts=True)
    labels = labels[(counts.float() / (h * w) >= settings.min_frequency) & (labels != -1)]
    if not len(labels):
        return points.new_zeros(n, h, w)
    masks = ids[:, None] == labels[None, :]
    sampled = sparseMask(
        masks, settings.points_per_entity, settings.sample_seed, randomSample=settings.sample_seed is None
    )
    sample_xyz, pixels = generatePclandPixelIdx(sampled, xyz, n, h, w, settings.points_per_entity)
    first_pixel = torch.stack([column.nonzero(as_tuple=True)[0][0] for column in sampled.T])
    cameras = intrinsics[first_pixel // (h * w)]
    rotations, translations = batch_epnp(sample_xyz, pixels, cameras)
    if settings.refine:
        with torch.enable_grad():
            rotations, translations = refine_poses(sample_xyz, pixels, cameras, rotations, translations)
    weights = masks.float()
    pixel_R = torch.einsum("ik,kjl->ijl", weights, rotations)
    pixel_t = torch.einsum("ik,kj->ij", weights, translations)
    camera_xyz = torch.bmm(pixel_R, xyz.unsqueeze(2)).squeeze(2) + pixel_t
    return camera_xyz[:, 2].reshape(n, h, w)
