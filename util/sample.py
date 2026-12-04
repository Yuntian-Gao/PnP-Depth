import torch
from torch.utils.data import Sampler


class SubsetRandomSampler(Sampler):
    """Shuffle a fixed, rank-local subset using the epoch seed."""

    def __init__(self, dataset, rank, num_replicas, seed):
        count = len(dataset) // num_replicas * num_replicas
        self.indices = range(rank, count, num_replicas)
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self), generator=generator).tolist()
        return (self.indices[i] for i in order)
