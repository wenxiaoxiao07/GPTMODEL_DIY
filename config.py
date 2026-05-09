from pathlib import Path
import os

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR  = ROOT_DIR / 'data' 
LOGS_DIR  = ROOT_DIR / 'logs'
MODELS_DIR = ROOT_DIR / 'models'

RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

# check
# print(f"RAW_DATA_DIR: {RAW_DATA_DIR}")
# print(f"PROCESSED_DATA_DIR: {PROCESSED_DATA_DIR}")

# # 模型参数
# model_config = {
#     'vocab_size': 50257,
#     'emb_dim': 768,
#     'context_length': 1024,
#     'drop_rate': 0.1,
#     'n_layers': 12,
#     'n_heads': 12,          # ← 原来是4，建议改为12
#     'qkv_bias': True,
# }
# MODEL_ID = "/home/user/data/2025/wen/Pre_Models/GPT2"

# # 训练参数
# training_config = {
#     'batch_size': 8,
#     'max_iters': 500000,
#     'learning_rate': 3e-4,
#     'min_lr': 1e-5,
#     'weight_decay': 0.1,
#     'grad_clip': 1.0,
#     'warmup_iters': 2000,
#     'eval_interval': 500,
#     'save_interval': 5000,
# }

# 数据量较小，模型参数过大可能导致过拟合和训练不稳定。建议调整如下：
# 模型参数
model_config = {
    'vocab_size': 50257,
    'emb_dim': 256,            # ✅ 768 → 256，减小嵌入维度
    'context_length': 128,     # ✅ 1024 → 128，减小上下文长度（必须小于 689-1=688）
    'drop_rate': 0.1,
    'n_layers': 4,             # ✅ 12 → 4，减少层数
    'n_heads': 4,              # ✅ 12 → 4（head_dim = 256/4 = 64，整除）
    'qkv_bias': True,
}

MODEL_ID = "/home/user/data/2025/wen/Pre_Models/GPT2"

# 训练参数
training_config = {
    'batch_size': 8,
    'max_iters': 3000,
    'learning_rate': 3e-4,
    'min_lr': 1e-5,
    'weight_decay': 0.1,
    'grad_clip': 1.0,
    'warmup_iters': 200,
    'eval_interval': 500,
    'save_interval': 5000,
}