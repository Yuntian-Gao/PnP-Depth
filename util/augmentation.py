import math

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms


def flip_image(image, depth, entity_mask, flip_type="horizontal"):
    """
    Flip the image, depth, and entity mask based on the flip type.

    Args:
        image (torch.Tensor): The input image tensor. (B, 3, H, W)
        depth (torch.Tensor): The input depth tensor. (B, 1, H, W)
        entity_mask (torch.Tensor): The input entity mask tensor. (B, 1, H, W)
        flip_type (str): The type of flip to apply ('horizontal' (0), 'vertical' (1) or 'diagonal'(2)).

    Returns:
        tuple: The flipped image, depth, and entity mask tensors.
    """
    with torch.no_grad():
        if flip_type == "horizontal" or flip_type == 0:
            dim = [3]
        elif flip_type == "vertical" or flip_type == 1:
            dim = [2]
        elif flip_type == "diagonal" or flip_type == 2:
            dim = [2, 3]
        else:
            print("============= Invalid flip_type ===============")
            return image, depth, entity_mask
        image = torch.flip(image, dim)
        depth = torch.flip(depth, dim)
        entity_mask = torch.flip(entity_mask, dim)
        return image, depth, entity_mask


def color_transform(image, brightness=0.0, contrast=1.0, saturation=1.0, hue=0.0):
    """
    Apply color transformations to the input image.

    Args:
        image (torch.Tensor): The input image tensor. (B, 3, H, W)
        brightness (float): Brightness adjustment factor. 0 means black, 1 means original, 2 means twice as bright.
        contrast (float): Contrast adjustment factor. 0 means solid gray, 1 means original.
        saturation (float): Saturation adjustment factor. 0 means grayscale, 1 means original.
        hue (float): Hue adjustment factor. Range is [-0.5, 0.5].

    Returns:
        torch.Tensor: The color transformed image tensor.
    """
    with torch.no_grad():
        # Save original shape for later
        original_shape = image.shape

        # Reshape if batch dimension is present
        if len(image.shape) == 4:
            B, C, H, W = image.shape
            image = image.view(-1, H, W)

        # Create color jitter transform
        color_jitter = transforms.ColorJitter(
            brightness=brightness, contrast=contrast, saturation=saturation, hue=hue
        )

        # Convert to PIL for transformation
        transformed_images = []
        for img in image:
            # Convert to PIL
            pil_img = transforms.ToPILImage()(img)
            # Apply transform
            transformed_pil = color_jitter(pil_img)
            # Convert back to tensor
            transformed_tensor = transforms.ToTensor()(transformed_pil)
            transformed_images.append(transformed_tensor)

        # Stack back to tensor
        transformed = torch.stack(transformed_images)

        # Reshape back to original
        transformed = transformed.view(original_shape)

        return transformed


def random_color_transform(
    image,
    brightness_range=(0.99, 1.01),
    contrast_range=(0.99, 1.01),
    saturation_range=(0.99, 1.01),
    hue_range=(0.00, 0.01),
):
    """
    Apply random color transformations to the input image.

    Args:
        image (torch.Tensor): The input image tensor. (B, 3, H, W)
        brightness_range (tuple): Range for brightness adjustment.
        contrast_range (tuple): Range for contrast adjustment.
        saturation_range (tuple): Range for saturation adjustment.
        hue_range (tuple): Range for hue adjustment.

    Returns:
        torch.Tensor: The randomly color transformed image tensor.
    """
    with torch.no_grad():
        brightness = torch.FloatTensor(1).uniform_(*brightness_range).item()
        contrast = torch.FloatTensor(1).uniform_(*contrast_range).item()
        saturation = torch.FloatTensor(1).uniform_(*saturation_range).item()
        hue = torch.FloatTensor(1).uniform_(*hue_range).item()

        return color_transform(image, brightness, contrast, saturation, hue)


def cutmix(image1, image2, depth1, depth2, mask1, mask2, n_points_per_entity, lam=None, alpha=4, beta=0.5):
    """
    Apply CutMix augmentation between two images and their corresponding depth maps.
    CutMix cuts out a random rectangular region from image2/depth2 and pastes it onto image1/depth1.

    Args:
        image1 (torch.Tensor): First image tensor. (B, 3, H, W)
        image2 (torch.Tensor): Second image tensor. (B, 3, H, W)
        depth1 (torch.Tensor, optional): First depth tensor. (B, 1, H, W)
        depth2 (torch.Tensor, optional): Second depth tensor. (B, 1, H, W)
        mask1 (torch.Tensor): First entity mask tensor. (B, 1, H, W)
        mask2 (torch.Tensor): Second entity mask tensor. (B, 1, H, W)
        n_points_per_entity (int): Minimum number of points required for an entity.
        lam (float, optional): Lambda value for CutMix. If None, it will be sampled from a beta distribution.
        alpha (float): Alpha parameter for beta distribution to control the rectangle size.
        beta (float): Beta parameter for beta distribution to control the rectangle size.

    Returns:
        tuple: The cutmix augmented image tensor and depth tensor (if provided),
               plus the lambda coefficient representing the area ratio.
    """

    with torch.no_grad():
        if image1.shape != image2.shape:
            if depth1 is not None:
                return image1, depth1, 1.0
            return image1, 1.0

        B, C, H, W = image1.shape

        # Check depth maps if provided
        if depth1 is not None and depth2 is not None:
            assert depth1.shape[0] == B and depth2.shape[0] == B, "Batch sizes must match"
            assert depth1.shape[2:] == (H, W) and depth2.shape[2:] == (H, W), "Spatial dimensions must match"

        if mask1 is not None and mask2 is not None:
            assert mask1.shape[0] == B and mask2.shape[0] == B, "Batch sizes must match"
            assert mask1.shape[2:] == (H, W) and mask2.shape[2:] == (H, W), "Spatial dimensions must match"

        # Sample lambda from beta distribution
        if lam is None:
            lam = np.random.beta(alpha, beta)  # expectation = a / (a + b)
        cut_rat = math.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        # Randomly select center position of the patch
        cx = np.random.randint(0, W)
        cy = np.random.randint(0, H)

        # Calculate patch boundaries
        bbx1 = min(max(cx - cut_w // 2, 0), W)
        bby1 = min(max(cy - cut_h // 2, 0), H)
        bbx2 = min(max(cx + cut_w // 2, 0), W)
        bby2 = min(max(cy + cut_h // 2, 0), H)

        # Mix images
        mixed_images = image1.clone()
        for i in range(B):
            mixed_images[i, :, bby1:bby2, bbx1:bbx2] = image2[i, :, bby1:bby2, bbx1:bbx2]

        # Calculate actual lambda
        actual_lam = 1.0 - (bbx2 - bbx1) * (bby2 - bby1) / (W * H)

        mixed_depths = depth1.clone()
        mixed_mask = torch.zeros_like(mask1)
        for i in range(B):
            mixed_depths[i, :, bby1:bby2, bbx1:bbx2] = depth2[i, :, bby1:bby2, bbx1:bbx2]
            mixed_mask[i] = update_cutmix_entity_mask(
                mask1[i], mask2[i], (bbx1, bby1, bbx2, bby2), n_points_per_entity
            )
        return mixed_images, mixed_depths, mixed_mask, actual_lam


def update_cutmix_entity_mask(mask1, mask2, bbox, n_points_per_entity):
    """Merge two entity masks within the CutMix box and retain labels with enough sampled pixels."""
    with torch.no_grad():
        device = mask1.device
        bbx1, bby1, bbx2, bby2 = bbox

        mask_out = mask1.clone().detach()

        patch2 = mask2[:, bby1:bby2, bbx1:bbx2].clone()

        mask_out[:, bby1:bby2, bbx1:bbx2] = 0

        mask_out_np = mask_out.cpu().numpy()
        patch2_np = patch2.cpu().numpy()
        id_intersection = np.intersect1d(mask_out_np, patch2_np)

        if len(id_intersection) == 0:
            mask_out[:, bby1:bby2, bbx1:bbx2] = patch2
            return mask_out

        if 0 in id_intersection and len(id_intersection) == 1:
            mask_out[:, bby1:bby2, bbx1:bbx2] = patch2
            return mask_out

        n_id_needed = len(id_intersection) - (1 if 0 in id_intersection else 0)

        mask_out_unique = np.unique(mask_out_np)

        max_color = int(mask_out_unique.max())
        id_unused = np.setdiff1d(np.arange(max_color + 1), mask_out_unique)

        if n_id_needed > len(id_unused):
            additional_needed = n_id_needed - len(id_unused)
            additional_unused = np.arange(max_color + 1, max_color + 1 + additional_needed)
            id_unused = np.concatenate([id_unused, additional_unused])

        unused_idx = 0
        for id_ in id_intersection:
            if id_ == 0:
                continue

            if unused_idx >= len(id_unused):
                new_unused = max_color + 1 + unused_idx
                id_unused = np.append(id_unused, new_unused)

            new_id = id_unused[unused_idx]
            patch2[patch2 == id_] = new_id
            unused_idx += 1

        mask_out[:, bby1:bby2, bbx1:bbx2] = patch2

        mask_out = check_entity_points_num(mask_out, n_points_per_entity)

        mask_out = mask_out.to(device).long()

        return mask_out


def continuous_mask(mask):
    with torch.no_grad():
        mask_np = mask.cpu().numpy()
        mask_unique = np.unique(mask_np)
        id_mapping = {num: i for i, num in enumerate(mask_unique)}

        for old_id, new_id in id_mapping.items():
            mask[mask == old_id] = new_id
        return mask


def check_entity_points_num(mask, n_points_per_entity):
    with torch.no_grad():
        unique_colors, counts = torch.unique(mask, return_counts=True)
        small_entities = unique_colors[counts < n_points_per_entity]
        for num in small_entities:
            mask[mask == num] = 0

        return mask


def affine_transform(image, depth, entity_mask, angle, center, scale, shear, translation):
    """Warp the image, depth and instance IDs with the same affine transformation."""
    with torch.no_grad():
        C, H, W = image.shape
        device = image.device

        angle_rad = angle * np.pi / 180.0

        if isinstance(scale, (int, float)):
            sx = sy = scale
        else:
            sx, sy = scale

        if isinstance(shear, (int, float)):
            shx = shy = shear * np.pi / 180.0
        else:
            shx, shy = [s * np.pi / 180.0 for s in shear]

        T1 = torch.tensor([[1, 0, -center[0]], [0, 1, -center[1]], [0, 0, 1]], dtype=torch.float32).to(device)

        R = torch.tensor(
            [
                [np.cos(angle_rad), -np.sin(angle_rad), 0],
                [np.sin(angle_rad), np.cos(angle_rad), 0],
                [0, 0, 1],
            ],
            dtype=torch.float32,
        ).to(device)

        S = torch.tensor([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=torch.float32).to(device)

        SH = torch.tensor([[1, np.tan(shx), 0], [np.tan(shy), 1, 0], [0, 0, 1]], dtype=torch.float32).to(
            device
        )

        T2 = torch.tensor([[1, 0, center[0]], [0, 1, center[1]], [0, 0, 1]], dtype=torch.float32).to(device)

        T3 = torch.tensor(
            [[1, 0, translation[0]], [0, 1, translation[1]], [0, 0, 1]], dtype=torch.float32
        ).to(device)

        M = T3 @ T2 @ SH @ S @ R @ T1

        affine_matrix = M[:2, :].unsqueeze(0)

        image_batch = image.unsqueeze(0)  # [1, C, H, W]
        depth_batch = depth.unsqueeze(0)  # [1, C, H, W]
        mask_batch = entity_mask.unsqueeze(0)  # [1, C, H, W]

        grid = F.affine_grid(affine_matrix, size=image_batch.size(), align_corners=True)

        transformed_image = F.grid_sample(
            image_batch, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        transformed_depth = F.grid_sample(
            depth_batch, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        transformed_mask = F.grid_sample(
            mask_batch.float(), grid, mode="nearest", padding_mode="zeros", align_corners=True
        )

        transformed_image = transformed_image.squeeze(0)
        transformed_depth = transformed_depth.squeeze(0)
        transformed_mask = transformed_mask.squeeze(0).long()

        return transformed_image, transformed_depth, transformed_mask


def rigid_transform_bodies(
    image,
    depth,
    entity_mask,
    n_points_per_entity,
    rotation_range=(-15, 15),
    translation_range=(-0.1, 0.1),
    scale_range=(0.9, 1.1),
    shear_range=(-5, 5),
    transform_prob=0.5,
    transform_ratio=0.5,
):
    """
    Apply rigid body transformations to selected entities in the image.

    Args:
        image (torch.Tensor): RGB image tensor (B, 3, H, W)
        depth (torch.Tensor): Depth map tensor (B, 1, H, W)
        entity_mask (torch.Tensor): Entity mask tensor (B, 1, H, W) where each number represents a rigid body
        n_points_per_entity (int): Minimum number of points required for an entity
        rotation_range (tuple): Range of rotation angles in degrees (min, max)
        translation_range (tuple): Range of translation as fraction of image dimensions (min, max)
        scale_range (tuple): Range of scaling factors (min, max)
        shear_range (tuple): Range of shear angles in degrees (min, max)
        transform_prob (float): Probability of transforming each entity
        transform_ratio (float): Ratio of entities to transform
        background_color (tuple): RGB color to use for background (empty areas after transformation)

    Returns:
        tuple: Transformed image, depth map, and entity mask
    """
    with torch.no_grad():
        device = image.device
        B, _, H, W = image.shape

        transformed_images = image.clone()
        transformed_depths = depth.clone()
        transformed_masks = entity_mask.clone()

        for b in range(B):
            if np.random.random() < transform_prob:
                curr_image = transformed_images[b]
                curr_depth = transformed_depths[b]
                curr_mask = transformed_masks[b]

                mask_unique = np.unique(curr_mask.cpu().numpy())
                mask_unique = mask_unique[mask_unique > 0]

                if len(mask_unique) == 0:
                    continue

                np.random.shuffle(mask_unique)
                n_transform_entities = max(1, int(len(mask_unique) * transform_ratio))
                selected_entities = mask_unique[:n_transform_entities]

                for entity in selected_entities:
                    if np.random.random() < transform_prob:
                        entity_curr_mask = curr_mask == entity

                        image_curr = torch.zeros_like(curr_image)
                        depth_curr = torch.zeros_like(curr_depth)
                        mask_curr = torch.zeros_like(curr_mask)

                        image_curr[:, entity_curr_mask[0]] = curr_image[:, entity_curr_mask[0]]
                        depth_curr[:, entity_curr_mask[0]] = curr_depth[:, entity_curr_mask[0]]
                        mask_curr[:, entity_curr_mask[0]] = curr_mask[:, entity_curr_mask[0]]

                        angle = np.random.uniform(rotation_range[0], rotation_range[1])
                        center = (np.random.uniform(0, 1) * W, np.random.uniform(0, 1) * H)
                        scale = np.random.uniform(scale_range[0], scale_range[1])
                        shear = np.random.uniform(shear_range[0], shear_range[1])
                        translation = (
                            np.random.uniform(translation_range[0], translation_range[1]) * W,
                            np.random.uniform(translation_range[0], translation_range[1]) * H,
                        )

                        image_curr, depth_curr, mask_curr = affine_transform(
                            image_curr, depth_curr, mask_curr, angle, center, scale, shear, translation
                        )

                        curr_image[:, entity_curr_mask[0]] = image_curr[:, entity_curr_mask[0]]
                        curr_depth[:, entity_curr_mask[0]] = depth_curr[:, entity_curr_mask[0]]
                        curr_mask[:, entity_curr_mask[0]] = mask_curr[:, entity_curr_mask[0]].byte()

                curr_mask = check_entity_points_num(curr_mask, n_points_per_entity)

                transformed_images[b] = curr_image
                transformed_depths[b] = curr_depth
                transformed_masks[b] = curr_mask

        return transformed_images, transformed_depths, transformed_masks


def batch_augmentation(
    batch,
    p=[0.25, 0.25, 0.25, 0.25],
    flip_type="horizontal",
    brightness_range=(0.99, 1.01),
    contrast_range=(0.99, 1.01),
    saturation_range=(0.99, 1.01),
    hue_range=(0.00, 0.01),
    select_n_batch=1,
    n_points_per_entity=50,
    lam=None,
    alpha=4,
    beta=0.5,
    rotation_range=(-15, 15),
    translation_range=(-0.1, 0.1),
    scale_range=(0.9, 1.1),
    shear_range=(-5, 5),
    transform_prob=0.5,
    transform_ratio=0.5,
    random_seed=None,
):
    need_init_rt = True
    with torch.no_grad():
        old_torch_state = torch.get_rng_state()
        old_numpy_state = np.random.get_state()

        if random_seed is not None:
            torch.manual_seed(random_seed)
            np.random.seed(random_seed)

        try:
            images = batch["image"]
            depths = batch["depth"]
            entitys = batch["entity"]

            choice = np.random.choice(["none", "flip", "color_transform", "rigid_transform"], p=p)
            print(choice)
            if choice == "none":
                return batch, need_init_rt
            elif choice == "flip":
                mixed_images, mixed_depths, mixed_mask = flip_image(images, depths, entitys, flip_type)
            elif choice == "color_transform":
                mixed_images = random_color_transform(
                    images, brightness_range, contrast_range, saturation_range, hue_range
                )
                mixed_depths = depths
                mixed_mask = entitys
            # elif choice == 'cut_mix':
            #     idx1, idx2 = torch.randint(0, images.size(0), size=(2, select_n_batch))
            #     mixed_images, mixed_depths, mixed_mask, actual_lam = cutmix(images[idx1], images[idx2],
            #                                                             depths[idx1], depths[idx2],
            #                                                             entitys[idx1], entitys[idx2],
            #                                                             n_points_per_entity, lam, alpha, beta)

            else:
                mixed_images, mixed_depths, mixed_mask = rigid_transform_bodies(
                    images,
                    depths,
                    entitys,
                    n_points_per_entity,
                    rotation_range,
                    translation_range,
                    scale_range,
                    shear_range,
                    transform_prob,
                    transform_ratio,
                )

            batch["image"] = mixed_images
            batch["depth"] = mixed_depths
            batch["entity"] = mixed_mask

            return batch, need_init_rt
        finally:
            torch.set_rng_state(old_torch_state)
            np.random.set_state(old_numpy_state)
