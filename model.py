import torch
from torch import nn
from torch.nn import functional as F

class NeRF(nn.Module):
    def __init__(self, pos_dim, view_dim, hidden_dim=256):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(pos_dim, hidden_dim)] +
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(7)]
        )
        # positional encoding added in again for some reason
        self.skip_layer = nn.Linear(pos_dim + hidden_dim, hidden_dim)
        # density gets its own layer
        self.density_out = nn.Linear(hidden_dim, 1)
        # layer before view inserted
        self.feature_out = nn.Linear(hidden_dim, hidden_dim)
        # layer with view
        self.color_layer = nn.Linear(hidden_dim + view_dim, 128)
        # last layer
        self.rgb_out = nn.Linear(128, 3)
        
        # initialize density bias to positive value
        nn.init.normal_(self.density_out.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.density_out.bias, 0.1)

    def forward(self, pos, view):
        x = pos
        for i in range(4):
            x = F.relu(self.layers[i](x))
        #skip connection referenced in appendix A
        x = torch.cat([x, pos], dim=-1)
        x = F.relu(self.skip_layer(x))
        for i in range(4, 8):
            x = F.relu(self.layers[i](x))
        density = self.density_out(x)
        feat = self.feature_out(x)
        #no activation
        h = torch.cat([feat, view], dim=-1)
        h = F.relu(self.color_layer(h))
        rgb = self.rgb_out(h)
        
        #ensure density is nonnegative and sigmoid on RGB
        # density = F.relu(density)
        density = F.softplus(density - 1.0)  # Subtract 1 to start small
        rgb = torch.sigmoid(rgb)
        return rgb, density