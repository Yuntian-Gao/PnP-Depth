from bisect import bisect_right
from itertools import accumulate

import torch
from torch.utils.data import Dataset

from .arkDataset import ARKDataset
from .grapNetDataset import GrapNetDataset
from .hammerDataset import HammerDataset
from .matterport3dDataset import Matterport3dDataset
from .scannetDataset import ScannetDataset

DATASETS = {
    "scannet": ScannetDataset,
    "matterport3d": Matterport3dDataset,
    "ark": ARKDataset,
    "hammer": HammerDataset,
    "grapNet_seen": GrapNetDataset,
    "grapNet_similar": GrapNetDataset,
    "grapNet_novel": GrapNetDataset,
}


def selectDataset(datasetName, config):
    if datasetName not in DATASETS:
        raise ValueError(f"Invalid dataset name: {datasetName}")
    return DATASETS[datasetName](config)


class ConcatBaseDataset(Dataset):
    """Index multiple datasets with a single rank-local shared pose cache."""

    def __init__(self, config, local_rank, logger):
        self.datasets = []
        for name in config.train.datasets:
            if local_rank == 0:
                logger.info("Loading dataset %s", name)
            self.datasets.append(selectDataset(name, config))
        self.end_indices = list(accumulate(len(ds) for ds in self.datasets))
        count = sum(len(ds) for ds in self.datasets)
        self.sharedRs = torch.zeros(count, config.train.pose_slots, 3, 3).share_memory_()
        self.sharedTs = torch.zeros(count, config.train.pose_slots, 3).share_memory_()

    def __len__(self):
        return len(self.sharedRs)

    def __getitem__(self, idx):
        index = bisect_right(self.end_indices, idx)
        start = self.end_indices[index - 1] if index else 0
        sample = self.datasets[index][idx - start]
        sample.update(idx=idx, R=self.sharedRs[idx], t=self.sharedTs[idx])
        return sample

    def updateRT(self, idx, R, t):
        self.sharedRs[idx] = R
        self.sharedTs[idx] = t

    def setAugIntrinsic(self, enabled):
        for ds in self.datasets:
            ds.setAugIntrinsic(enabled)
