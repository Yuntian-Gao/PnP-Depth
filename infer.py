"""Evaluate PnP_Depth against ground-truth depth."""

from collections import defaultdict
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.concatDataset import selectDataset
from models.pnp_depth import PnP_Depth
from settings import config_argument, load_config
from util.metric import depth_metrics
from util.pnp import pnp_depth, remap_entity_ids_for_mask_robustness


def load_model(config, device):
    model = PnP_Depth(config.model)
    state = torch.load(config.infer.checkpoint, map_location="cpu")
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model.to(device).eval()


@torch.no_grad()
def predict(config):
    settings = config.infer
    if not 0 < settings.keep_id_ratio <= 1:
        raise ValueError("infer.keep_id_ratio must be in (0, 1]")
    config.train.augment_intrinsics = False
    config.train.shared_poses = False
    dataset = selectDataset(settings.dataset, config)
    loader = DataLoader(dataset, batch_size=settings.batch_size, num_workers=settings.workers, shuffle=False)
    torch.cuda.set_device(settings.gpu)
    device = torch.device("cuda", settings.gpu)
    model = load_model(config, device)

    totals = defaultdict(float)
    valid_batches = 0
    for step, batch in enumerate(tqdm(loader, desc="Evaluating PnP depth")):
        points = model(batch["image"].to(device))
        entities = remap_entity_ids_for_mask_robustness(
            batch["entity"].to(device), settings.keep_id_ratio, settings.mask_seed, step
        )
        depths = pnp_depth(points, entities, batch["intrinsic"].to(device), settings)
        scores = depth_metrics(depths, batch["depth"].to(device).squeeze(1))
        if scores is not None:
            valid_batches += 1
            for name, score in scores.items():
                totals[name] += score

    if valid_batches == 0:
        raise ValueError(f"No ground-truth depths above 0.001 m in {settings.dataset}")
    averages = {name: total / valid_batches for name, total in totals.items()}
    summary = "\n".join(f"{name}: {score:.6f}" for name, score in averages.items())
    directory = settings.output / settings.dataset
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / f"metrics-{datetime.now():%Y%m%d-%H%M%S-%f}.txt"
    report.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Saved {report}")
    return averages


if __name__ == "__main__":
    predict(load_config(config_argument(__doc__)))
