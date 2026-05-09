import torch    
from dataset import GPTDataset

class GPTDataloader:
    '''自定义Dataloader，每一次随机采样一段文本'''
    def __init__(self,dataset,batch_size,shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
    
    def __iter__(self):
        while True:
            x_list, y_list = [], []
            for _ in range(self.batch_size):
                x,y = self.dataset.get_random_chunk()
                x_list.append(x)
                y_list.append(y)
            yield torch.stack(x_list), torch.stack(y_list)