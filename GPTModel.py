import torch
import torch.nn as nn
from TransformerBlock import TransformerBlock

class GPTModel(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.tok_embedding = nn.Embedding(config['vocab_size'], config['emb_dim'])
        self.pos_embedding = nn.Embedding(config['context_length'], config['emb_dim'])
        self.dropout = nn.Dropout(config['drop_rate'])

        self.trf_layers = nn.Sequential(
            *[TransformerBlock(config) for _ in range(config['n_layers'])]
        )
        self.final_norm = nn.LayerNorm(config['emb_dim'])
        self.out_head = nn.Linear(config['emb_dim'], config['vocab_size'], bias=False)
    def forward(self,x):
        batch_size,seq_len = x.shape
        token_embeds = self.tok_embedding(x)    # 获取token嵌入
        pos_embeds = self.pos_embedding(torch.arange(seq_len, device=x.device))  # 获取位置嵌入
        x = token_embeds + pos_embeds
        x = self.dropout(x)
        x = self.trf_layers(x)  # 通过transformer层
        x = self.final_norm(x)  # 通过LayerNorm层
        logits = self.out_head(x)  # 获取输出logits
        return logits