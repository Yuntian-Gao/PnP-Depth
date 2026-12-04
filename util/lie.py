import torch


def So3to_so3(R):
    """Convert a batch of rotation matrices to rotation vectors."""
    K = R.shape[0]
    device = R.device

    cos_theta = (torch.diagonal(R, dim1=-2, dim2=-1).sum(dim=-1) - 1) / 2
    theta = torch.acos(torch.clamp(cos_theta, -1 + 1e-6, 1 - 1e-6))

    sin_theta = torch.sin(theta)
    factor = theta / (2 * sin_theta + 1e-6)
    log_R = torch.stack(
        [R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], dim=1
    ) * factor.unsqueeze(1)

    return log_R


def SE3_to_se3_batch(Rs, ts):
    """Return batched twists with rotation in the first three components and translation in the last three."""
    K = Rs.shape[0]

    traces = torch.diagonal(Rs, dim1=-2, dim2=-1).sum(-1)  # [K]
    thetas = torch.acos(torch.clamp((traces - 1) / 2, -1 + 1e-6, 1 - 1e-6))  # [K]

    small_angle_mask = thetas < 1e-6  # [K]

    omega_hat = torch.zeros((K, 3, 3), dtype=Rs.dtype, device=Rs.device)  # [K, 3, 3]
    omega = torch.zeros((K, 3), dtype=Rs.dtype, device=Rs.device)  # [K, 3]

    non_small_angles = ~small_angle_mask
    if non_small_angles.any():
        Rs_non_small = Rs[non_small_angles]
        thetas_non_small = thetas[non_small_angles].unsqueeze(-1)  # [M, 1]

        omega_hat[non_small_angles] = (Rs_non_small - Rs_non_small.transpose(1, 2)) / (
            2 * torch.sin(thetas_non_small).unsqueeze(-1)
        )

        omega[non_small_angles] = (
            torch.stack(
                [
                    omega_hat[non_small_angles, 2, 1],
                    omega_hat[non_small_angles, 0, 2],
                    omega_hat[non_small_angles, 1, 0],
                ],
                dim=1,
            )
            * thetas_non_small
        )

    xi = torch.cat([omega, ts], dim=-1)  # [K, 6]

    return xi


def se3_to_SE3_batch(xi):
    """Convert batched twists to rotation matrices and translation vectors."""
    K = xi.shape[0]
    omega = xi[:, :3]  # [K, 3]
    t = xi[:, 3:]  # [K, 3]

    theta = torch.norm(omega, dim=-1, keepdim=True)  # [K, 1]
    small_angle_mask = theta.squeeze(-1) < 1e-6  # [K]

    Rs = torch.eye(3, dtype=xi.dtype, device=xi.device).unsqueeze(0).repeat(K, 1, 1)  # [K, 3, 3]

    non_small_angles = ~small_angle_mask
    if non_small_angles.any():
        omega_unit = omega[non_small_angles] / (theta[non_small_angles] + 1e-8)
        theta_non_small = theta[non_small_angles]  # [M, 1]

        omega_hat = torch.zeros((omega_unit.shape[0], 3, 3), dtype=xi.dtype, device=xi.device)
        omega_hat[:, 0, 1] = -omega_unit[:, 2]
        omega_hat[:, 0, 2] = omega_unit[:, 1]
        omega_hat[:, 1, 0] = omega_unit[:, 2]
        omega_hat[:, 1, 2] = -omega_unit[:, 0]
        omega_hat[:, 2, 0] = -omega_unit[:, 1]
        omega_hat[:, 2, 1] = omega_unit[:, 0]

        I = torch.eye(3, dtype=xi.dtype, device=xi.device).unsqueeze(0)  # [1, 3, 3]

        Rs[non_small_angles] = (
            I
            + torch.sin(theta_non_small).unsqueeze(-1) * omega_hat
            + (1 - torch.cos(theta_non_small)).unsqueeze(-1) * torch.matmul(omega_hat, omega_hat)
        )

    Rs[small_angle_mask] = torch.eye(3, dtype=xi.dtype, device=xi.device)

    ts = t

    return Rs, ts
