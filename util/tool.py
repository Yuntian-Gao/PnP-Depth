import time

import torch


def hat_so3(v: torch.Tensor) -> torch.Tensor:
    """
    v: (..., 3)
    return: (..., 3, 3) skew matrix [v]_x
    """
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    O = torch.zeros_like(vx)
    M = torch.stack(
        [
            torch.stack([O, -vz, vy], dim=-1),
            torch.stack([vz, O, -vx], dim=-1),
            torch.stack([-vy, vx, O], dim=-1),
        ],
        dim=-2,
    )
    return M


def laplace_cov_pose_gn(
    PclGTMasked: torch.Tensor,  # X: (K,M,3)
    PclPreMasked: torch.Tensor,  # Y: (K,M,3)
    R_star: torch.Tensor,
    t_star: torch.Tensor,
    sigma: float = 1.0,
    damping: float = 1e-4,
) -> torch.Tensor:
    """Approximate batched 6-by-6 pose covariances from the Gauss-Newton normal matrix."""
    X = PclGTMasked
    Y = PclPreMasked
    K, M, _ = X.shape
    device, dtype = X.device, X.dtype

    Y_cam = torch.einsum("kij,kmj->kmi", R_star, Y) + t_star[:, None, :]  # (K,M,3)

    # r = X - (RY + t)
    # residual = X - Y_cam

    # J_t = -I
    I3 = torch.eye(3, device=device, dtype=dtype)[None, None, :, :].expand(K, M, 3, 3)  # (K,M,3,3)
    J_t = -I3

    # J_w ≈ -R [Y]_x
    Y_x = hat_so3(Y)  # (K,M,3,3)
    RY_x = torch.einsum("kij,kmjl->kmil", R_star, Y_x)  # (K,M,3,3)
    J_w = -RY_x

    J = torch.cat([J_w, J_t], dim=-1)

    J_flat = J.reshape(K, M * 3, 6)  # (K,N,6)

    JTJ = torch.einsum("kni,knj->kij", J_flat, J_flat)
    JTJ = 0.5 * (JTJ + JTJ.transpose(-1, -2))

    I6 = torch.eye(6, device=device, dtype=dtype)[None].expand(K, 6, 6)
    JTJ = JTJ + (damping + 1e-8) * I6

    Sigma = (sigma**2) * torch.linalg.solve(JTJ, I6)
    Sigma = 0.5 * (Sigma + Sigma.transpose(-1, -2))
    return Sigma


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    # omega: (...,3)
    theta = torch.norm(omega, dim=-1, keepdim=True)  # (...,1)
    wx = hat_so3(omega / (theta + 1e-8))  # (...,3,3)
    I = torch.eye(3, device=omega.device, dtype=omega.dtype)
    I = I.expand(omega.shape[:-1] + (3, 3))
    A = torch.sin(theta)[..., None]  # (...,1,1)
    B = (1 - torch.cos(theta))[..., None]
    R = I + A * wx + B * (wx @ wx)
    # small angle approx
    small = theta.squeeze(-1) < 1e-6
    if small.any():
        wx0 = hat_so3(omega[small])  # use raw omega
        R[small] = I[small] + wx0
    return R


def sample_pose_laplace_right(R_star, t_star, Sigma, num_samples=1, jitter=1e-8):
    K = R_star.shape[0]
    S = num_samples
    device, dtype = R_star.device, R_star.dtype

    I6 = torch.eye(6, device=device, dtype=dtype)[None].expand(K, 6, 6)
    Sigma = 0.5 * (Sigma + Sigma.transpose(-1, -2)) + jitter * I6
    L = torch.linalg.cholesky(Sigma)

    eps = torch.randn(K, S, 6, device=device, dtype=dtype)
    delta = torch.einsum("kij,ksj->ksi", L, eps)  # (K,S,6)

    d_omega = delta[..., :3]  # (K,S,3)
    d_t = delta[..., 3:]  # (K,S,3)

    dR = so3_exp(d_omega.reshape(K * S, 3)).reshape(K, S, 3, 3)
    R_samp = torch.einsum("kij,ksjl->ksil", R_star, dR)  # R* dR
    t_samp = t_star[:, None, :] + d_t

    return R_samp, t_samp, delta


def assignUniqueIdForSingleChannel(segmentation: torch.Tensor) -> torch.Tensor:
    """Assign distinct entity IDs across the batch; map background label zero to -1."""
    N, _, H, W = segmentation.shape
    device = segmentation.device

    segmentation_flat = segmentation.view(N, H * W)

    offset = torch.arange(N, device=device) * 256  # (N,)
    adjusted_ids = segmentation_flat + offset.unsqueeze(1)  # (N, H*W)

    adjusted_ids_flat = adjusted_ids.view(-1)  # (N*H*W,)

    unique_ids, inverse_indices = torch.unique(adjusted_ids_flat, sorted=True, return_inverse=True)

    unique_id_map = torch.arange(1, unique_ids.size(0) + 1, device=device, dtype=torch.int32)

    original_values = unique_ids % 256
    is_background = original_values == 0
    unique_id_map[is_background] = -1

    entity_ids_flat = unique_id_map[inverse_indices]  # (N*H*W,)
    entity_ids = entity_ids_flat.view(N, H, W)

    return entity_ids


def depth2Pcl(depth, intrinsics):
    """
    Convert a depth map to a point cloud, considering resized images.

    Args:
        depth (torch.Tensor): Depth map of shape [B, 1, H, W].
        intrinsics (torch.Tensor): Camera intrinsics matrix of shape [B, 3, 3]

    Returns:
        torch.Tensor: Point cloud of shape [B, 3, H, W].
    """
    B, _, H, W = depth.shape

    # Extract intrinsics from matrix and reshape for broadcasting
    fx = intrinsics[:, 0, 0].view(B, 1, 1, 1)  # [B,1,1,1]
    fy = intrinsics[:, 1, 1].view(B, 1, 1, 1)
    cx = intrinsics[:, 0, 2].view(B, 1, 1, 1)
    cy = intrinsics[:, 1, 2].view(B, 1, 1, 1)

    # Create coordinate grid
    x = torch.arange(W, device=depth.device).float()  # [W,]
    y = torch.arange(H, device=depth.device).float()  # [H,]
    x, y = torch.meshgrid(x, y, indexing="xy")  # [H, W]
    x = x.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    y = y.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

    # Scale coordinates by intrinsics and depth
    X = (x - cx) * depth / fx  # [B,1,H,W]
    Y = (y - cy) * depth / fy
    Z = depth

    # Concatenate to form point cloud
    pcl = torch.cat((X, Y, Z), dim=1)  # [B,3,H,W]

    return pcl


def sparseMask(mask: torch.Tensor, minPixel: int, seed=42, randomSample=False) -> torch.Tensor:

    HW, K = mask.shape
    device = mask.device

    if randomSample:
        seed = int(time.time())

    torch.cuda.manual_seed(seed)
    torch.random.manual_seed(seed)
    rand_vals = torch.rand_like(mask, dtype=torch.float, device=device)

    rand_vals = rand_vals.masked_fill(~mask, float("inf"))

    topk_vals, topk_indices = torch.topk(rand_vals, k=minPixel, dim=0, largest=False, sorted=False)

    new_mask = torch.zeros_like(mask, dtype=torch.bool)

    K_indices = torch.arange(K, device=device).unsqueeze(0).expand(minPixel, K)

    new_mask[topk_indices, K_indices] = True

    return new_mask
