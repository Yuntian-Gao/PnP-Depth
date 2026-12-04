import os
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset.baseDataset import BaseDataset, BaseTransform


class Matterport3dTransform(BaseTransform):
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


class Matterport3dDataset(BaseDataset):
    def __init__(self, config):
        super().__init__(
            config.datasets["matterport3d"]["imageDir"],
            config.datasets["matterport3d"]["depthDir"],
            config.datasets["matterport3d"]["entityDir"],
            config.train.pose_slots,
            config.train.shared_poses,
        )

        self.intrinsicDir = config.datasets["matterport3d"]["intrinsicDir"]
        self.transform = Matterport3dTransform(
            resize=(518, 518), maxDepth=16.38375, minDepth=0, augIntrinsic=config.train.augment_intrinsics
        )

    def __getitem__(self, idx):

        img_name = os.path.join(self.image_dir, self.images[idx])
        img_stem = Path(img_name).stem

        match = re.search(r"_i(\d+)_", img_stem)
        cam_num = (
            match.group(1)
            if match
            else ValueError(
                f"{img_name}Expected 1 camera number, but got {len(match.groups())}: {match.groups()}"
            )
        )

        depth_image_stem = re.sub(r"_i(\d+)_", r"_d\1_", img_stem)
        depth_name = os.path.join(self.depth_dir, depth_image_stem + ".png")

        hash_part = img_stem.split("_i")[0]
        intrinsic_filename = f"{hash_part}_intrinsics_{cam_num}.txt"
        intrinsic_name = os.path.join(self.intrinsicDir, intrinsic_filename)

        entity_name = os.path.join(self.entity_dir, img_stem + ".npy")
        values = []
        with open(intrinsic_name, "r") as file:
            values = list(map(float, file.read().strip().split(" ")))

            if len(values) != 11:
                raise ValueError(f"Expected 11 intrinsic parameters, but got {len(values)}: {values}")

        image = cv2.imread(img_name)
        entity = np.load(entity_name)

        fx, fy, cx, cy = values[2:6]
        intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        return self.make_sample(idx, image, entity, intrinsic, depth_name)
