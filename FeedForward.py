import torch
import torch.nn as nn

class FeedForwardNetwork(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config['emb_dim'], 4*config['emb_dim']),  # 扩展维度
            nn.GELU(),  # 激活函数
            nn.Dropout(config['drop_rate']),
            nn.Linear(4*config['emb_dim'], config['emb_dim']),  # 恢复维度
        )
    def forward(self,x):
        return self.layers(x)