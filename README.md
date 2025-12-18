# NeRF Implementation

A PyTorch implementation of Neural Radiance Fields (NeRF) for novel view synthesis from 2D images.

## Overview

This project implements the NeRF paper: *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"* by Mildenhall et al. NeRF learns to represent a 3D scene as a continuous volumetric function that maps 3D coordinates and viewing directions to RGB colors and volume density.

## Features

- **Hierarchical Volume Sampling**: Coarse-to-fine sampling strategy for efficient rendering
- **Positional Encoding**: High-frequency encoding for better detail capture
- **Checkpointing**: Save and resume training from checkpoints
- **Weights & Biases Integration**: Real-time training monitoring
- **GPU Optimized**: Efficient batched ray processing with chunking

## Requirements

```bash
uv sync
```

## Project Structure

```
nerfs/
├── main.py              # Training script
├── model.py             # NeRF model architecture
├── dataset.py           # Ray dataset and data loading
├── optimizer.py         # Optimizer and scheduler setup
├── utils.py             # Utility functions (sampling, rendering)
├── config.yaml          # Configuration file
└── tiny_nerf_data.npz   # Training data
```

## Configuration

Edit `config.yaml` to customize training parameters:

```yaml
dataset:
  name: tiny_nerfs
  train_split: 0.95

training_opt:
  num_steps: 100001
  num_data_workers: 0
  batch_size: 1024
  chunk_size: 9192
  optimizer: Adam
  optim_params: {}
  scheduler: 'exponential'
  scheduler_params: {start_lr: 0.0005, end_lr: 0.00005}

stratified_samples: 32
hierarchical_samples: 64
t_start: 2.0
t_end: 6.0

positional_encoding:
  pos_deg: 10
  view_deg: 4
```

## Usage

### Training from Scratch

```bash
uv run main.py
```

### Resume Training from Checkpoint

Modify `main.py` to load a checkpoint:

```python
checkpoint = torch.load('nerf_checkpoint_step40000.pth')
nerf.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

Then run training starting from `checkpoint['step'] + 1`.

### Monitor Training

Training metrics are logged to Weights & Biases. View your run at:
```
https://wandb.ai/<your-username>/NeRF
```

## Model Architecture

The NeRF model consists of:
- **8 fully-connected layers** (256 hidden units) for position encoding
- **Skip connection** at layer 4 (concatenates input position)
- **Separate head** for density prediction
- **Additional layers** for view-dependent RGB color

## Rendering Pipeline

1. **Ray Generation**: Generate rays from camera poses
2. **Stratified Sampling**: Sample N_c points along each ray
3. **Coarse Pass**: Evaluate NeRF at sampled points
4. **Hierarchical Sampling**: Importance sampling of N_f additional points
5. **Fine Pass**: Re-evaluate NeRF with all samples
6. **Volume Rendering**: Composite colors using alpha compositing

## Training Details

- **Loss**: MSE between rendered and ground truth RGB
- **Optimizer**: Adam with learning rate decay
- **Batch Size**: 1024 rays per iteration
- **Checkpoints**: Saved every 10,000 steps
- **GPU Memory**: ~11GB for default settings

## Performance

On an NVIDIA A100 GPU:
- **Training Speed**: ~3-4 steps/second
- **Training Time**: ~7-8 hours for 100k steps
- **Memory Usage**: ~11GB VRAM

## Tips

- Use `screen` or `tmux` for long training runs
- Increase `batch_size` and `chunk_size` for faster training (if you have GPU memory)
- Monitor loss and density stats to ensure training is progressing
- Render test images periodically to check quality

## Troubleshooting

### Out of Memory (OOM)
- Reduce `batch_size` or `chunk_size` in config
- Reduce number of samples (`stratified_samples`, `hierarchical_samples`)

### Slow Training
- Increase `batch_size` for better GPU utilization
- Ensure data is on GPU (check for `.cpu()` → `.cuda()` transfers)

### Poor Quality
- Train longer (100k+ steps)
- Check positional encoding degrees
- Ensure hierarchical samples are sorted

## Citation

```bibtex
@inproceedings{mildenhall2020nerf,
  title={NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis},
  author={Ben Mildenhall and Pratul P. Srinivasan and Matthew Tancik and Jonathan T. Barron and Ravi Ramamoorthi and Ren Ng},
  year={2020},
  booktitle={ECCV},
}
```

## License

MIT