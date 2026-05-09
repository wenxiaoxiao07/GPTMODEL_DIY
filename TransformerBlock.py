import torch
import torch.nn as nn
from MutliHeadAttention import MultiHeadAttention
from FeedForward import FeedForwardNetwork


class TransformerBlock(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in = config['emb_dim'],
            d_out = config['emb_dim'],
            context_length = config['context_length'],
            dropout = config['drop_rate'],
            num_heads = config['n_heads'],
            qkv_bias = config['qkv_bias'],
        )
        self.ffn = FeedForwardNetwork(config)
        self.layer_norm1 = nn.LayerNorm(config['emb_dim'])
        self.layer_norm2 = nn.LayerNorm(config['emb_dim'])
        self.drop_out = nn.Dropout(config['drop_rate'])
         
    def forward(self,x):
        # 注意力模块的残差连接
        shortcut = x
        x = self.layer_norm1(x)
        x = self.att(x) # shape:[bacth_size, seq_len, emb_dim]
        x = self.drop_out(x)
        x = x + shortcut
        # 前馈网络的残差连接
        shortcut = x
        x = self.layer_norm2(x)
        x = self.ffn(x) # shape:[bacth_size, seq_len, emb_dim]
        x = self.drop_out(x)
        x = x + shortcut
        return x
