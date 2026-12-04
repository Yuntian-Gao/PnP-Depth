"""Load the experiment YAML and resolve the dataset catalog."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().with_name("config.yaml")


def config_argument(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args().config


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).expanduser().resolve()
    with path.open() as f:
        values = yaml.safe_load(f)
    root = path.parent / Path(values["data_root"]).expanduser()
    with (path.parent / values["catalog"]).open() as f:
        catalog = yaml.safe_load(f)
    datasets = {}
    for name, entry in catalog.items():
        folder = root / entry["folder"]
        spec = {"imageDir": "rgb", "depthDir": "depth", "entityDir": "mask", **entry}
        del spec["folder"]
        for key in ("imageDir", "depthDir", "entityDir", "intrinsicDir"):
            if key in spec:
                spec[key] = str(folder / spec[key])
        datasets[name] = spec

    train = SimpleNamespace(**values["train"])
    train.world_size = len(train.gpus)
    if not train.world_size or len(set(train.gpus)) != train.world_size:
        raise ValueError("train.gpus must list one or more distinct device IDs")
    train.batch_size = train.batch_per_gpu * train.world_size
    train.encoder_lr = train.encoder_lr_per_gpu * train.world_size
    train.decoder_lr = train.decoder_lr_per_gpu * train.world_size
    infer = SimpleNamespace(**values["infer"])
    infer.checkpoint = path.parent / infer.checkpoint
    infer.output = path.parent / infer.output
    return SimpleNamespace(train=train, infer=infer, model=values["model"], datasets=datasets)
