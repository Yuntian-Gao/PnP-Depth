import os
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset.baseDataset import BaseDataset, BaseTransform


class ARKTransform(BaseTransform):
    def __init__(self, resize, maxDepth, minDepth, augIntrinsic):
        super().__init__(resize, augIntrinsic)
        self.maxDepth = maxDepth
        self.minDepth = minDepth

    def __call__(self, image, depth, entity, intrinsic):
        imageSize = image.shape[:2]
        if self.augIntrinsic:
            image, intrinsic, entity, depth = self.augment(
                image, intrinsic, entity, depth, target_size=self.resize
            )
        else:
            intrinsic = self.adjustIntrinsic(intrinsic, imageSize)
        intrinsic = torch.from_numpy(intrinsic).float()

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        image = np.ascontiguousarray(image).astype(np.float32)
        image = self.to_tensor(image)
        if not self.augIntrinsic:
            image = torch.nn.functional.interpolate(
                image.unsqueeze(0), size=self.resize, mode="bilinear", align_corners=False
            )
        image = self.normalize(image).squeeze(0)

        if not self.augIntrinsic:
            entity = cv2.resize(entity, self.resize, interpolation=cv2.INTER_NEAREST)
        entity = np.ascontiguousarray(entity)
        entity = self.to_tensor(entity)
        entity = (entity * 255).byte()

        if depth is not None:
            depth = depth / np.float32(65535) * np.float32(self.maxDepth - self.minDepth) + np.float32(
                self.minDepth
            )
            depth = self.to_tensor(depth)
            if not self.augIntrinsic:
                depth = torch.nn.functional.interpolate(
                    depth.unsqueeze(0), size=self.resize, mode="bilinear"
                ).squeeze(0)

        return image, depth, entity, intrinsic


class ARKDataset(BaseDataset):
    def __init__(self, config):
        super().__init__(
            config.datasets["ark"]["imageDir"],
            config.datasets["ark"]["depthDir"],
            config.datasets["ark"]["entityDir"],
            config.train.pose_slots,
            config.train.shared_poses,
        )

        self.intrinsicDir = config.datasets["ark"]["intrinsicDir"]
        self.transform = ARKTransform(
            resize=(518, 518), maxDepth=65.535, minDepth=0, augIntrinsic=config.train.augment_intrinsics
        )

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.images[idx])
        img_stem = Path(img_name).stem
        entity_name = os.path.join(self.entity_dir, img_stem + ".npy")
        depth_name = os.path.join(self.depth_dir, self.images[idx])
        intrinsic_name = os.path.join(self.intrinsicDir, img_stem + ".pincam")
        values = []
        with open(intrinsic_name, "r") as file:
            values = list(map(float, file.read().strip().split(" ")))

            if len(values) != 6:
                raise ValueError(f"Expected 6 intrinsic parameters, but got {len(values)}: {values}")

        image = cv2.imread(img_name)
        entity = np.load(entity_name)

        _, _, fx, fy, cx, cy = values
        intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        return self.make_sample(idx, image, entity, intrinsic, depth_name)
