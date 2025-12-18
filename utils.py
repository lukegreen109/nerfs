import torch
from torch import nn

"""Section 5.1: Positional Encoding"""

class Positional_Encoder(nn.Module):
    def __init__(self, n_freqs, dtype=torch.float64):
        super().__init__()
        # self.freqs = torch.pow(2, torch.arange(n_freqs, dtype=dtype)) * torch.pi
        self.register_buffer('freqs', torch.pow(2, torch.arange(n_freqs, dtype=dtype)) * torch.pi)
        self.n_freqs = n_freqs

    def forward(self,x):
        device = x.device
        thetas = x[:, :, None] * self.freqs[None, None, :].to(device)
        sines = torch.sin(thetas)
        cosines = torch.cos(thetas)
        interweaved = torch.empty(x.shape[0], x.shape[1],2*self.n_freqs, device=device, dtype=x.dtype)
        interweaved[:, :, 0::2] = sines
        interweaved[:, :, 1::2] = cosines
        return interweaved
    

"""Section 4: Volume Rendering with Radiance Fields"""

def accumulated_transmittance(density, delta):
    device = density.device
    batch_size = delta.shape[0]
    exp_term = torch.cumsum(density * delta, dim=1)
    exp_term = torch.cat([torch.zeros(batch_size,1, device=device), exp_term[:,:-1]], dim=1)
    T = torch.exp(-exp_term)

    return T

def color_estimate(color, density, samples):
    device = density.device
    delta = torch.roll(samples, shifts=-1, dims=1) - samples
    delta[:,-1] = 1e10 # this was unclear from paper
    # print(delta)
    delta = delta.to(device)
    T = accumulated_transmittance(density, delta)
    alpha = 1.0 - torch.exp(-density * delta)
    w = T * alpha # to be used later with heirarchical sampling
    ray_color = torch.sum(w.unsqueeze(-1) * color, dim=1)
    # num_samples, batch_size, rgb = ray_color.shape

    return ray_color, w

"""Section 4: Stratified Sampling"""

def stratified_sampling(start, end, batch_size, n_samples=64, device='cpu'):
    delta = (end - start) / n_samples
    unif_samples = delta * torch.rand(batch_size, n_samples, device=device)
    strat_samples = unif_samples + torch.linspace(start, end, n_samples, device=device)
    
    return strat_samples

"""Section 5.2: Hierarchical Volume Sampling"""

def hierarchical_sampling(w, stratified_samples, n_samples=128):
    device = w.device
    batch_size, n_strat_samples = w.shape
    w_pdf = w / (torch.sum(w, dim=1, keepdim=True) + 1e-10)
    w_cdf = torch.cumsum(w_pdf, dim=1)
    w_cdf = torch.cat([torch.zeros(batch_size,1, device=device), w_cdf], dim=1)

    unif_samples = torch.rand(batch_size, n_samples, device=device)
    indices = torch.searchsorted(w_cdf, unif_samples, right=True) - 1
    indices = indices.clamp(0, n_strat_samples - 1)
    
    delta = torch.roll(stratified_samples, shifts=-1, dims=1) - stratified_samples

    # torch.gather() grabs the entries at specified indices for tensors
    w_cdf_entries = torch.gather(w_cdf, 1, indices)
    delta_entries = torch.gather(delta, 1, indices)
    stratified_samples_entries = torch.gather(stratified_samples, 1, indices)

    # samples = (unif_samples - w_cdf[indices]) / delta[indices] + stratified_samples[indices]
    samples = (unif_samples - w_cdf_entries) / delta_entries + stratified_samples_entries

    return samples


"""Section 5.3: Loss"""

def ColorLoss(course_rgb, fine_rgb, gt_rgb):
    coarse_loss = torch.sum((course_rgb - gt_rgb)**2)
    fine_loss = torch.sum((fine_rgb - gt_rgb)**2)

    return coarse_loss + fine_loss

"""Section 3-4: Camera Ray Preprocessing"""
def get_all_rays(images, poses, focal):

    device = images.device
    n,h,w,_ = images.shape

    i,j = torch.meshgrid(torch.arange(w, device=device), torch.arange(h, device=device), indexing='xy')

    dirs = torch.stack([
        (i - w * 0.5) / focal,
        -(j - h * 0.5) / focal,
        -torch.ones_like(i)
    ], dim=-1) # [H,W,3]

    # Rotate ray directions from camera to world
    # [1,h,w,1,3] * [n,1,1,3,3] -> [n,h,w,3,3] then torch.sum with dim=-1 gives [n,h,w,3]
    rays_d = torch.sum(dirs[None, :, :, None, :] * poses[:, None, None, :3, :3], dim=-1)
    # [n,h,w,3]
    rays_o = poses[:, None, None, :3, 3].expand(rays_d.shape) # [n,h,w,3]

    # Flatten to [n*h*w,3]
    rays_o = rays_o.reshape(-1, 3)
    rays_d = rays_d.reshape(-1, 3)
    rgb = images.reshape(-1,3)
    return rays_o, rays_d, rgb



def get_rays(h, w, focal, c2w):

    i,j = torch.meshgrid(torch.arange(w), torch.arange(h), indexing='xy')

    dirs = torch.stack([
        (i - w * 0.5) / focal,
        -(j - h * 0.5) / focal,
        -torch.ones_like(i)
    ], dim=-1)

    # Rotate ray directions from camera to world
    rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)
    rays_o = c2w[:3, 3].expand(rays_d.shape)

    # Flatten
    rays_o = rays_o.reshape(-1, 3)
    rays_d = rays_d.reshape(-1, 3)
    return rays_o, rays_d