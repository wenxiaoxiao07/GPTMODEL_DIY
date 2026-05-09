# 数据集定义
import torch
from torch.utils.data import Dataset

class GPTDataset(Dataset):
    '''读取文本文件，构建训练样本'''
    def __init__(self,
                file_path,
                tokenizer,
                max_length=1024,
                ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # 读取文本文件并进行分词
        with open(file_path,'r',encoding='utf-8') as f:
            raw_text = f.read()

            # 使用tokenizer对文本进行编码，得到token ID列表
            self.tokens = torch.tensor(
                self.tokenizer.encode(raw_text),
                dtype=torch.long,
            )

    def __len__(self):
        # 总共可以切的样本数
        return max(1, (len(self.tokens) - 1) // self.max_length)

    def __getitem__(self, idx):
        start = idx * self.max_length
        end = start + self.max_length + 1  # +1 因为输入输出错开一位
        
        chunk = self.tokens[start:end]
        x = chunk[:-1]  # 输入
        y = chunk[1:]   # 目标（下一个token）
        return x, y

    def get_random_chunk(self):
        """用于随机采样，增加数据多样性"""
        start = torch.randint(0, len(self.tokens) - self.max_length - 1, (1,)).item()
        chunk = self.tokens[start : start + self.max_length + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y