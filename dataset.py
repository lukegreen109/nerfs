import torch
from torch.utils.data import Dataset

class RayDataset(Dataset):
    def __init__(self, all_rays_o, all_rays_d, all_rgb):
        self.rays_o = all_rays_o
        self.rays_d = all_rays_d
        self.rgb = all_rgb

    def __len__(self):
        return self.rays_o.shape[0]
    
    def __getitem__(self, idx):
        return self.rays_o[idx], self.rays_d[idx], self.rgb[idx]