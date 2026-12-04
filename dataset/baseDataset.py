import os
from abc import ABC, abstractmethod

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset


class BaseTransform:
    def __init__(self, resize, augIntrinsic=False):
        self.resize = resize
        self.augIntrinsic = augIntrinsic
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.to_tensor = transforms.ToTensor()

    @abstractmethod
    def __call__(self):
        pass

    def adjustIntrinsic(self, intrinsic, imageSize):
        """
        intrinsic: [3,3]
        imageSize: [H,W]
        """
        fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]

        fx = fx * self.resize[1] / imageSize[1]
        fy = fy * self.resize[0] / imageSize[0]
        cx = cx * self.resize[1] / imageSize[1]
        cy = cy * self.resize[0] / imageSize[0]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    def augment(self, image, intrinsic, entity=None, depth=None, maxScale=1.1, target_size=(518, 518)):
        H, W = target_size
        H0, W0 = image.shape[:2]
        C = image.shape[2] if len(image.shape) == 3 else 1

        # Step 1: Compute minimum scale factors for x/y directions
        minScale_x = W / W0
        minScale_y = H / H0

        # Step 2: Choose scale factors for x/y directions
        sx = maxScale if minScale_x > maxScale else np.random.uniform(minScale_x, maxScale)
        sy = maxScale if minScale_y > maxScale else np.random.uniform(minScale_y, maxScale)

        # Step 3: Resize image with independent scaling
        new_width = int(np.round(W0 * sx))
        new_height = int(np.round(H0 * sy))

        resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        # Handle entity map (use nearest neighbor interpolation)
        resized_entity = None
        if entity is not None:
            resized_entity = cv2.resize(entity, (new_width, new_height), interpolation=cv2.INTER_NEAREST)

        # Handle depth map (use linear interpolation)
        resized_depth = None
        if depth is not None:
            resized_depth = cv2.resize(depth, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        # Step 4: Center crop/pad to target size
        x1 = int(np.round((new_width - W) / 2))
        y1 = int(np.round((new_height - H) / 2))

        imageAug = np.zeros((H, W, C), dtype=resized_image.dtype)

        # Source ROI in resized image
        src_left = max(x1, 0)
        src_top = max(y1, 0)
        src_right = min(x1 + W, new_width)
        src_bottom = min(y1 + H, new_height)

        # Destination ROI in output image
        dst_left = max(-x1, 0)
        dst_top = max(-y1, 0)
        dst_right = dst_left + (src_right - src_left)
        dst_bottom = dst_top + (src_bottom - src_top)

        # Copy image
        if C == 1:
            imageAug[dst_top:dst_bottom, dst_left:dst_right, 0] = resized_image[
                src_top:src_bottom, src_left:src_right
            ]
        else:
            imageAug[dst_top:dst_bottom, dst_left:dst_right] = resized_image[
                src_top:src_bottom, src_left:src_right
            ]

        # Copy entity map
        entityAug = None
        if resized_entity is not None:
            entityAug = np.zeros((H, W), dtype=resized_entity.dtype)
            entityAug[dst_top:dst_bottom, dst_left:dst_right] = resized_entity[
                src_top:src_bottom, src_left:src_right
            ]

        # Copy depth map
        depthAug = None
        if resized_depth is not None:
            depthAug = np.zeros((H, W), dtype=resized_depth.dtype)
            depthAug[dst_top:dst_bottom, dst_left:dst_right] = resized_depth[
                src_top:src_bottom, src_left:src_right
            ]

        # Step 5: Update intrinsic matrix
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]

        # Real offsets (floating point precision)
        x1_real = (new_width - W) / 2
        y1_real = (new_height - H) / 2

        # Update intrinsic parameters
        intrinsicAug = intrinsic.copy()
        intrinsicAug[0, 0] = fx * sx  # fx'
        intrinsicAug[1, 1] = fy * sy  # fy'
        intrinsicAug[0, 2] = cx * sx - x1_real  # cx'
        intrinsicAug[1, 2] = cy * sy - y1_real  # cy'

        print(f"sx:{sx}, sy:{sy}")

        return imageAug, intrinsicAug, entityAug, depthAug

    def setAugIntrinsic(self, augIntrinsic):
        self.augIntrinsic = augIntrinsic


class BaseDataset(Dataset, ABC):
    def __init__(self, image_dir, depth_dir, entity_dir, maxEntityNum, createSharedMemory=True):
        self.prediction_only = False
        self.entity_dir = entity_dir
        self.image_dir = image_dir
        self.depth_dir = depth_dir

        self.images = os.listdir(image_dir)

        self.createSharedMemory = createSharedMemory
        if createSharedMemory:
            self.sharedRs = torch.zeros(
                (len(self.images), maxEntityNum, 3, 3), dtype=torch.float32
            ).share_memory_()
            self.sharedTs = torch.zeros(
                (len(self.images), maxEntityNum, 3), dtype=torch.float32
            ).share_memory_()
        else:
            self.sharedRs = None
            self.sharedTs = None

    def __len__(self):
        return len(self.images)

    def make_sample(self, idx, image, entity, intrinsic, depth_path, read_mode=cv2.IMREAD_UNCHANGED):
        depth = None
        if not self.prediction_only:
            if depth_path.endswith(".npy"):
                depth = np.load(depth_path)
            else:
                depth = cv2.imread(depth_path, read_mode)
                if depth is None:
                    raise FileNotFoundError(depth_path)
        image, depth, entity, intrinsic = self.transform(image, depth, entity, intrinsic)
        sample = {"image": image, "entity": entity, "intrinsic": intrinsic, "idx": idx}
        if not self.prediction_only:
            sample["depth"] = depth
            if self.createSharedMemory:
                sample["R"], sample["t"] = self.getRT(idx)
        return sample

    def get_image_path(self, idx):
        return os.path.join(self.image_dir, self.images[idx])

    def updateRT(self, idx, R, t):
        """
        R [maxEntityNum,3,3]
        t [maxEntityNum,3]
        """
        assert self.createSharedMemory
        self.sharedRs[idx] = R
        self.sharedTs[idx] = t

    def getRT(self, idx):
        if self.createSharedMemory:
            return self.sharedRs[idx], self.sharedTs[idx]
        else:
            return None, None

    def setAugIntrinsic(self, augIntrinsic):
        self.transform.setAugIntrinsic(augIntrinsic)

    @abstractmethod
    def __getitem__(self, idx):
        """Load the image and its associated observations for this dataset."""
        pass
