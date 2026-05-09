# 实现文本分类的精细化微调的数据集类，继承自torch.utils.data.Dataset。
# 该类负责读取预处理后的文本数据文件，进行分词编码，并根据指定的最大长度进行填充或截断，以便于后续的模型训练。

# 创建数据加载器
# 但是，由于每一个数据的长度不一，需要对其进行处理，为最大程度保留信息，我们将每一个数据都填充到最大长度。
# 如果文本长度超过最大长度，则会发生截断。
import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
class SimpleDataset(Dataset):
    def __init__(self,data_file,tokenizer,max_length=None,padding_token_id=None):
        self.data = pd.read_json(data_file,lines=True)
        self.tokenizer = tokenizer
        #预分词文本
        ## 存在一个问题，就是直接全部进行分词之后再进行截断，数据本身不会出错，但是会浪费资源和算力
        if max_length is None:
            # 先不分词，算出百分位数的长度，再进行分词和截断
            temp_encoded = [self.tokenizer.encode(text) for text in self.data['input']]
            max_length = int(np.percentile([len(encoded) for encoded in temp_encoded], 90))
            self.max_length = max(max_length, 1) # 鲁棒性处理，至少保证max_length不小于1
            # 用算出的max_length进行分词和截断
            self.encoded_datas = [
                self.tokenizer.encode(text, truncation=True, max_length=max_length) 
                for text in self.data['input']
            ]
        else:
            self.max_length = max_length
            # 直接在encode时进行截断，避免先生成完整的编码再进行截断，节省资源和算力
            self.encoded_datas = [
                self.tokenizer.encode(text, truncation=True, max_length=max_length) 
                for text in self.data['input']
            ]

        # self.encoded_datas = [self.tokenizer.encode(text) for text in self.data['input']]

        # if max_length is None:
        #     self.max_length = self._percentile_longest_encoded_length()
        # else:
        #     self.max_length = max_length
        #     # 如果序列文本长度超过max_length,会发生截断
        #     self.encoded_datas = [
        #         encoded[:self.max_length] 
        #         for encoded in self.encoded_datas 
        #     ]
        


        # 如果文本长度不够max_length,会发生填充
        if padding_token_id is not None:
            self.encoded_datas = [
                # 使用左填充的方式，让真实文本靠右，最后一个token永远是真实文本的最后一个token。
                [padding_token_id] * (self.max_length - len(encoded)) + encoded
                for encoded in self.encoded_datas
            ]

    def __len__(self):
        return len(self.encoded_datas)

    def __getitem__(self,index):
        label = self.data.iloc[index]['output']
        encoded = self.encoded_datas[index]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )
    # 如果一昧将序列文本进行填充到最大长度，会导致大量的无效信息被引入到模型中，影响模型的训练效果。
    # def _longest_encoded_length(self):
    #     return max(len(encoded) for encoded in self.encoded_datas)

    # 使用百分位截断法，将文本长度限制在某个百分位数上，既能保留大部分信息，又能避免过长的文本对模型训练的影响。
    def _percentile_longest_encoded_length(self,percentile=90):
        '''确定序列长度的百分位数'''
        lengths = [len(encoded) for encoded in self.encoded_datas]
        # 使用numpy的percentile函数计算指定百分位数的长度
        computed_length = int(np.percentile(lengths, percentile))
        # 鲁棒性处理，至少保证max_length不小于1
        return max(computed_length, 1)