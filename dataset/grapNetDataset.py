import os
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset.baseDataset import BaseDataset, BaseTransform


class GrapNetTransform(BaseTransform):
    def __init__(self, resize, maxDepth, minDepth):
        super().__init__(resize)
        self.maxDepth = maxDepth
        self.minDepth = minDepth

    def __call__(self, image, depth, entity, intrinsic):
        imageSize = image.shape[:2]
        intrinsic = self.adjustIntrinsic(intrinsic, imageSize)
        intrinsic = torch.from_numpy(intrinsic).float()

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0

        image = np.ascontiguousarray(image).astype(np.float32)
        image = self.to_tensor(image)
        image = torch.nn.functional.interpolate(
            image.unsqueeze(0), size=self.resize, mode="bilinear", align_corners=False
        )

        image = self.normalize(image).squeeze(0)

        entity = cv2.resize(entity, self.resize, interpolation=cv2.INTER_NEAREST)
        entity = np.ascontiguousarray(entity)
        entity = self.to_tensor(entity)
        entity = (entity * 255).byte()

        if depth is not None:
            depth = depth / 65535.0 * np.float32(self.maxDepth - self.minDepth) + np.float32(self.minDepth)
            depth = self.to_tensor(depth)
            depth = torch.nn.functional.interpolate(
                depth.unsqueeze(0), size=self.resize, mode="bilinear"
            ).squeeze(0)

        return image, depth, entity, intrinsic


class GrapNetDataset(BaseDataset):
    def __init__(self, config):

        self.imageDir = config.datasets[config.infer.dataset]["imageDir"]
        self.depthDir = config.datasets[config.infer.dataset]["depthDir"]
        self.entityDir = config.datasets[config.infer.dataset]["entityDir"]
        self.intrinsicDir = config.datasets[config.infer.dataset]["intrinsicDir"]
        self.datasetName = config.infer.dataset
        super().__init__(
            self.imageDir,
            self.depthDir,
            self.entityDir,
            config.train.pose_slots,
            config.train.shared_poses,
        )

        self.transform = GrapNetTransform(resize=(518, 518), maxDepth=65.535, minDepth=0)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.images[idx])
        img_stem = Path(img_name).stem
        entity_name = os.path.join(self.entity_dir, img_stem + ".npy")
        depth_name = os.path.join(self.depth_dir, self.images[idx])
        values = []
        intrinsic_name = os.path.join(self.intrinsicDir, img_stem + ".txt")
        with open(intrinsic_name, "r") as file:
            for line in file:
                line = line.strip()

                line_values = list(map(float, line.split()))
                values.extend(line_values)
                if len(values) >= 9:
                    break

        if len(values) != 9:
            raise ValueError(f"Expected 9 values for 3x3 intrinsic matrix, got {len(values)}: {values}")

        intrinsic = np.array(values[:9]).reshape(3, 3)

        image = cv2.imread(img_name)
        entity = np.load(entity_name)

        return self.make_sample(idx, image, entity, intrinsic, depth_name)
