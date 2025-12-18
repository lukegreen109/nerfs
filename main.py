import time
import yaml
import itertools
import wandb
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import RayDataset
from optimizer import create_optimizer, create_scheduler
from model import NeRF
from utils import *


if __name__ == "__main__":
    
    wandb.init(
        project="NeRF",
        name="run_1"
    )

    # load config file
    with open('config.yaml', 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        f.close()

    # load the data
    data = np.load('tiny_nerf_data.npz')
    images = torch.from_numpy(data['images'])
    poses = torch.from_numpy(data['poses'])
    focal = torch.from_numpy(data['focal'])

    # training split
    num_images = images.shape[0]
    train_split = config['dataset']['train_split']
    train_len = int(num_images * train_split)
    test_len = num_images - train_len
    # rays
    train_rays_o, train_rays_d, train_rgb = get_all_rays(images[:train_len], poses[:train_len], focal)
    test_rays_o, test_rays_d, test_rgb = get_all_rays(images[train_len:], poses[train_len:], focal)
    # dataset
    train_dset = RayDataset(train_rays_o, train_rays_d, train_rgb)
    test_dset = RayDataset(test_rays_o, test_rays_d, test_rgb)
    # loaders
    batch_size = config['training_opt']['batch_size']
    chunk_size = config['training_opt']['chunk_size']
    train_loader = DataLoader(train_dset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    infinite_loader = itertools.cycle(train_loader)
    test_loader = DataLoader(test_dset, batch_size=batch_size, shuffle=True, num_workers=0)

    # positional encoder
    L_pos = config['positional_encoding']['pos_deg']
    L_view = config['positional_encoding']['view_deg']
    pos_encoder = Positional_Encoder(L_pos).cuda()
    view_encoder = Positional_Encoder(L_view).cuda()

    # instantiate model and move to cuda
    nerf = NeRF(pos_dim=3*2*L_pos,view_dim=3*2*L_view).cuda()
    checkpoint = torch.load(f'nerf_checkpoint_step40000.pth')
    nerf.load_state_dict(checkpoint['model_state_dict'])

    # optimizer
    optimizer = create_optimizer(nerf, config)
    lr_scheduler = create_scheduler(optimizer, config)

    # training loop
    num_steps = config['training_opt']['num_steps']
    start_time = time.time()

    for step in range(checkpoint['step']+1,num_steps):
        rays_o, rays_d, rgb = next(infinite_loader)
        rays_o = rays_o.cuda()
        rays_d = rays_d.cuda()
        rgb = rgb.cuda()

        current_batch_size = rays_o.shape[0]

        # Config
        t_start = config['t_start']
        t_end = config['t_end']
        N_c = config['stratified_samples']
        N_f = config['hierarchical_samples']
        
        # Coarse pass
        strat_samples = stratified_sampling(t_start, t_end, current_batch_size, N_c, device='cuda')
        ray_samples1 = rays_o[:,None,:] + strat_samples[:,:,None] * rays_d[:,None,:]
        
        samples_flat = ray_samples1.reshape(-1, 3)
        views_flat = rays_d.repeat_interleave(N_c, dim=0)
        
        encoded_pos = pos_encoder(samples_flat).reshape(samples_flat.shape[0], -1)
        encoded_view = view_encoder(views_flat).reshape(views_flat.shape[0], -1)
        
        if samples_flat.shape[0] <= chunk_size:
            rgb_out, density_out = nerf(encoded_pos, encoded_view)
        else:
            rgb_chunks, density_chunks = [], []
            for i in range(0, samples_flat.shape[0], chunk_size):
                rgb_c, density_c = nerf(
                    encoded_pos[i:i+chunk_size], 
                    encoded_view[i:i+chunk_size]
                )
                rgb_chunks.append(rgb_c)
                density_chunks.append(density_c)
            rgb_out = torch.cat(rgb_chunks, dim=0)
            density_out = torch.cat(density_chunks, dim=0)
        
        rgb_along_rays = rgb_out.reshape(current_batch_size, N_c, 3)
        density_along_rays = density_out.reshape(current_batch_size, N_c)
        rgb_c, w = color_estimate(rgb_along_rays, density_along_rays, strat_samples)

        # Fine pass
        hier_samples = hierarchical_sampling(w, strat_samples, N_f)
        total_samples = torch.cat([hier_samples, strat_samples], dim=-1)
        total_samples, _ = torch.sort(total_samples, dim=-1)
        
        ray_samples2 = rays_o[:,None,:] + total_samples[:,:,None] * rays_d[:,None,:]
        samples_flat2 = ray_samples2.reshape(-1, 3)
        views_flat2 = rays_d.repeat_interleave(N_c + N_f, dim=0)
        
        encoded_pos2 = pos_encoder(samples_flat2).reshape(samples_flat2.shape[0], -1)
        encoded_view2 = view_encoder(views_flat2).reshape(views_flat2.shape[0], -1)
        
        if samples_flat2.shape[0] <= chunk_size:
            rgb_out2, density_out2 = nerf(encoded_pos2, encoded_view2)
        else:
            rgb_chunks2, density_chunks2 = [], []
            for i in range(0, samples_flat2.shape[0], chunk_size):
                rgb_c_chunk, density_c_chunk = nerf(
                    encoded_pos2[i:i+chunk_size],
                    encoded_view2[i:i+chunk_size]
                )
                rgb_chunks2.append(rgb_c_chunk)
                density_chunks2.append(density_c_chunk)
            rgb_out2 = torch.cat(rgb_chunks2, dim=0)
            density_out2 = torch.cat(density_chunks2, dim=0)
        
        rgb_along_rays2 = rgb_out2.reshape(current_batch_size, N_c + N_f, 3)
        density_along_rays2 = density_out2.reshape(current_batch_size, N_c + N_f)
        rgb_f, _ = color_estimate(rgb_along_rays2, density_along_rays2, total_samples)

        # Loss and backward
        loss = ColorLoss(rgb_c, rgb_f, rgb)
        wandb.log({"loss": loss.item(), "step": step}) # log to WandB
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nerf.parameters(), max_norm=1.0)
        optimizer.step()
        lr_scheduler.step()

        if step % 1000 == 0:
            elapsed = time.time() - start_time
            steps_per_sec = (step + 1) / elapsed if step > 0 else 0
            print(f"Step {step} | Loss: {loss.item():.4f} | Speed: {steps_per_sec:.1f} steps/s")
            
            with torch.no_grad():
                test_pos = torch.randn(10, 3*2*L_pos).cuda()
                test_view = torch.randn(10, 3*2*L_view).cuda()
                test_rgb, test_density = nerf(test_pos, test_view)
                print(f"  Density: [{test_density.min().item():.4f}, {test_density.max().item():.4f}]")

        if step % 10000 == 0 and step > 0:
            torch.save({
                'step': step,
                'model_state_dict': nerf.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, f'nerf_checkpoint_step{step}.pth')
            print(f"Checkpoint saved at step {step}")

        




