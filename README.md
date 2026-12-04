# PnP_Depth

## Environment

```bash
conda create -n PnP_Depth python=3.10.18 -y
conda activate PnP_Depth
python -m pip install -r requirements.txt
```

Cache ViT-L/14 once. For offline use, copy the populated PyTorch Hub cache. [DINOv2](https://github.com/facebookresearch/dinov2/tree/9c7e3245797cf7be5b5729445a4af1272bd610df)

```bash
python -c "import torch; torch.hub.load('facebookresearch/dinov2:9c7e3245797cf7be5b5729445a4af1272bd610df', 'dinov2_vitl14', trust_repo=True, skip_validation=True)"
```

If needed, set `export LD_LIBRARY_PATH="/xxx/nvidia-driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`.

## Data

Set `data_root` in `config.yaml` and folder names in `dataset/catalog.yaml`. Align each depth map and mask to its RGB image.

```text
/xxx/datasets/<dataset-or-split>/
├── rgb/<frame>.png
├── depth/<frame>.png
├── mask/<frame>.npy
└── calib/<frame>.txt
```

| Dataset | RGB / depth | Intrinsics |
| --- | --- | --- |
| [ScanNet](https://github.com/ScanNet/ScanNet) | Same filename, depth in mm | One `key: value` per line for `fx, fy, cx, cy` |
| [Matterport3D](https://niessner.github.io/Matterport/) | `<pano>_i0_1.jpg` / `<pano>_d0_1.png`, 4000 units/m | `<pano>_intrinsics_0.txt`, 11 values |
| [ARKitScenes](https://github.com/apple/ARKitScenes/blob/main/DATA.md) | Same filename, depth in mm | `<frame>.pincam` with `width height fx fy cx cy` |
| [HAMMER](https://github.com/Junggy/HAMMER-dataset) | Same filename, depth in mm | 3 × 3 matrix |
| [GraspNet](https://graspnet.net/) | Same filename, depth in mm | 3 × 3 matrix, one folder per split |

Save depth as 16-bit PNG. Generate masks with EntitySeg and save each as `<RGB stem>.npy` (`H × W`, `uint8`, background 0, instance IDs 1–255). [EntitySeg / CropFormer](https://github.com/qqlu/Entity/tree/main/Entityv2)

## Train

```bash
python train.py --config config.yaml
```

Set `train.datasets`, `train.gpus`, and `train.batch_per_gpu`. The best weights are saved as `PnP_Depth_best.pth`.

## Test

```bash
python infer.py --config config.yaml
```

- Set `infer.checkpoint` to your trained weights.
- `infer.dataset` defaults to `hammer`. GraspNet accepts `grapNet_seen`, `grapNet_similar`, or `grapNet_novel`.
- RMSE, AbsRel, SqRel, and δ₁–δ₃ score raw PnP depth wherever ground truth exceeds 0.001 m, including zero predictions.
- Scores are averaged over batches with valid depth, printed, and saved to `<infer.output>/<dataset>/metrics-*.txt`.
