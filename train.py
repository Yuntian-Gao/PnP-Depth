"""Train PnP_Depth with the VGGT head."""

import logging
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from dataset.concatDataset import ConcatBaseDataset
from lossPCL import RtInvariantLoss
from models.pnp_depth import PnP_Depth
from settings import config_argument, load_config
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from util.augmentation import batch_augmentation
from util.optimizeRt import Optimize3DtransformRt
from util.sample import SubsetRandomSampler


def initializeWeightXavier(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def make_loaders(dataset, config, rank):
    n_train = int(config.train.split * len(dataset))
    subsets = random_split(
        dataset,
        [n_train, len(dataset) - n_train],
        generator=torch.Generator().manual_seed(config.train.seed),
    )
    return [
        DataLoader(
            subset,
            sampler=SubsetRandomSampler(subset, rank, config.train.world_size, config.train.seed),
            batch_size=config.train.batch_size // config.train.world_size,
            num_workers=config.train.workers,
            persistent_workers=config.train.workers > 0,
            pin_memory=True,
        )
        for subset in subsets
    ]


def batch_loss(model, criterion, dataset, batch, pose_epoch, config, rank, validation):
    images, depths, entities, intrinsics, rotations, translations = (
        batch[key].cuda(rank, non_blocking=True)
        for key in ("image", "depth", "entity", "intrinsic", "R", "t")
    )
    assert not (entities < 0).any()
    if torch.isnan(images).any():
        print("images is nan")
        return None, None
    with torch.cuda.amp.autocast(enabled=config.train.amp, dtype=torch.float16):
        points = model(images)
    if torch.isnan(points).any():
        logging.info("outputs is nan")
        return None, None
    points = points.float()
    rotations, translations = Optimize3DtransformRt(
        dataset,
        batch["idx"],
        pose_epoch,
        points,
        depths,
        entities,
        intrinsics,
        config,
        rotations,
        translations,
        val=validation,
    )
    if rotations is None or translations is None:
        return points, None
    return points, criterion(points, rotations, translations, depths, intrinsics)


def iterate(loader, rank, label):
    return tqdm(loader, desc=label, leave=False, position=0) if rank == 0 else loader


def record_loss(writer, phase, loss, epoch, loader, index):
    if writer is not None:
        writer.add_scalar(f"{phase}/loss_iter", loss, epoch * len(loader) + index)


def run_training(rank, config, logger, writer):
    model = PnP_Depth(config.model)
    model.depth_head.apply(initializeWeightXavier)
    # DINOv2 only uses its mask token during pretraining.
    if hasattr(model.pretrained, "mask_token"):
        model.pretrained.mask_token.requires_grad_(False)
    model = DDP(model.cuda(rank), device_ids=[rank], find_unused_parameters=False)
    optimizer = optim.AdamW(
        [
            {
                "params": [p for p in model.module.pretrained.parameters() if p.requires_grad],
                "lr": config.train.encoder_lr,
            },
            {"params": model.module.depth_head.parameters(), "lr": config.train.decoder_lr},
        ],
        weight_decay=config.train.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)
    scaler = torch.cuda.amp.GradScaler(enabled=config.train.amp)
    criterion = RtInvariantLoss().cuda(rank)
    dataset = ConcatBaseDataset(config, rank, logger)
    train_loader, val_loader = make_loaders(dataset, config, rank)
    best_val_loss = float("inf")

    for epoch in range(config.train.epochs):
        if rank == 0:
            print(f"Epoch {epoch + 1}/{config.train.epochs}")
        model.train()
        train_loader.sampler.set_epoch(epoch)
        dataset.setAugIntrinsic(config.train.augment_intrinsics)
        reset_pose = config.train.augment_intrinsics
        train_loss = 0.0
        for i, batch in enumerate(iterate(train_loader, rank, "Training")):
            if config.train.augmentation:
                batch, reset_pose = batch_augmentation(batch, p=[0.25] * 4, random_seed=int(time.time()))
            optimizer.zero_grad(set_to_none=True)
            points, loss = batch_loss(
                model, criterion, dataset, batch, 0 if reset_pose else epoch, config, rank, False
            )
            if points is None:
                continue
            skip = torch.tensor(int(loss is None), device=rank)
            dist.all_reduce(skip)
            if skip.item():
                # Give every rank the same backward/optimizer step if any pose is invalid.
                loss = points.sum() * 0.0
            else:
                value = loss.item()
                train_loss += value
                record_loss(writer, "train", value, epoch, train_loader, i)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        train_loss /= len(train_loader)

        val_loss = 0.0
        if epoch % config.train.validate_every == 0:
            dataset.setAugIntrinsic(False)
            val_loader.sampler.set_epoch(epoch)
            model.eval()
            with torch.no_grad():
                for i, batch in enumerate(iterate(val_loader, rank, "Validation")):
                    points, loss = batch_loss(
                        model, criterion, dataset, batch, 0 if reset_pose else epoch, config, rank, True
                    )
                    if points is None:
                        continue
                    value = loss.item() if loss is not None else 0.0
                    val_loss += value
                    record_loss(writer, "val", value, epoch, val_loader, i)
            val_loss /= len(val_loader)

        if rank == 0:
            if writer is not None:
                writer.add_scalar("train/loss_epoch", train_loss, epoch + 1)
                writer.add_scalar("val/loss_epoch", val_loss, epoch + 1)
                writer.add_scalar("lr/encoder", optimizer.param_groups[0]["lr"], epoch + 1)
            message = f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
            print(message)
            logger.info("%s,lr:%s", message, scheduler.get_last_lr())
        scheduler.step()
        if rank == 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "PnP_Depth_best.pth")
            print("Model saved!")


def mainWorker(local_rank, config):
    logger = logging.getLogger(__name__)
    writer = None
    if local_rank == 0:
        directory = Path("logs")
        directory.mkdir(exist_ok=True)
        logging.basicConfig(
            filename=directory / time.strftime("training_%Y-%m-%d %H:%M:%S.log"),
            format="%(asctime)s - %(levelname)s - %(message)s",
            level=logging.INFO,
            filemode="w",
        )
        if config.train.tensorboard:
            writer = SummaryWriter(directory / "tensorboard" / time.strftime("%Y%m%d-%H%M%S"))
        logger.info("Starting training")
        logger.info("Training settings: %s", vars(config.train))
    torch.manual_seed(config.train.seed)
    torch.cuda.manual_seed(config.train.seed)
    torch.cuda.manual_seed_all(config.train.seed)
    os.environ["PYTHONHASHSEED"] = str(config.train.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_device(local_rank)
    try:
        dist.init_process_group(
            "nccl", init_method="tcp://127.0.0.1:23458", world_size=config.train.world_size, rank=local_rank
        )
        run_training(local_rank, config, logger, writer)
    finally:
        if writer is not None:
            writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    config = load_config(config_argument(__doc__))
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, config.train.gpus))
    mp.spawn(mainWorker, nprocs=config.train.world_size, args=(config,))


if __name__ == "__main__":
    main()
