import torch
import torch.nn as nn
import config
from torch.optim.lr_scheduler import CosineAnnealingLR
import os, json, math
from tqdm import tqdm
from transformers import AutoTokenizer
from GPTModel import GPTModel
from dataset import GPTDataset
from dataloader import GPTDataloader

# ----1、超参数的配置
model_config = config.model_config

training_config = config.training_config

# ----2、学习率调度器
def get_lr(iter_num, warmup_iters, max_iters, learning_rate, min_lr=1e-5):
    if iter_num < warmup_iters:
        return learning_rate * iter_num / warmup_iters       
    decay_iters = iter_num - warmup_iters
    decay_total = max_iters - warmup_iters
    cosine_decay = 0.5 * (1 + math.cos(math.pi * decay_iters / decay_total))
    return max(min_lr, cosine_decay * learning_rate)        

# ----3、训练函数
def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    print(f"分词器加载成功！")
    # 初始化模型
    model = GPTModel(config=model_config).to(device)
    print(f"模型初始化成功！")
    print(f"模型参数量：{sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # 初始化优化器
    optimizer = torch.optim.AdamW(
        params = model.parameters(),
        lr = training_config['learning_rate'],
        weight_decay = training_config['weight_decay'],
        betas = (0.9, 0.95),
        eps = 1e-8,
    )
    # 加载数据
    dataset = GPTDataset(
        file_path = config.DATA_DIR / 'simple_training_data.txt',
        tokenizer = tokenizer,
        max_length = model_config['context_length'],
    )
    dataloader = GPTDataloader(
        dataset = dataset,
        batch_size = training_config['batch_size'],
        shuffle = True,
    )

    data_iter = iter(dataloader)

    # # 创建输出目录
    # os.makedirs("checkpoints", exist_ok=True)
    # os.makedirs("logs", exist_ok=True)

    # ✅ 修复: 确保目录存在
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 训练循环
    iter_num  = 0
    best_val_loss = float('inf')
    best_model_path = None
    log_file = open(config.LOGS_DIR / "train_log.txt", "w")

    # --------训练主循环-------------
    model.train()
    with tqdm(total=training_config['max_iters'],desc="Training") as pbar:
        while iter_num < training_config['max_iters']:
            iter_num += 1

            # 获取batch
            x, y = next(data_iter)
            x, y = x.to(device), y.to(device)

            # ✅ 修复: 学习率调度参数正确
            lr = get_lr(
                iter_num=iter_num,
                warmup_iters=training_config['warmup_iters'],
                max_iters=training_config['max_iters'],
                learning_rate=training_config['learning_rate'],
                min_lr=training_config['min_lr'],
            )

            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            
            # 前向传播
            logits = model(x)   # shape: [batch_size, seq_len, vocab_size]
            
            # 计算交叉熵损失
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, model_config['vocab_size']),  # [batch_size*seq_len, vocab_size]
                y.view(-1)  # [batch_size*seq_len]
            )

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪
            nn.utils.clip_grad_norm_(
                parameters=model.parameters(), 
                max_norm=training_config['grad_clip']
            )
            optimizer.step()

            current_loss = loss.item()
            # 更新进度条显示
            pbar.set_postfix(
                loss=f"{current_loss:.4f}", 
                best_loss=f"{best_val_loss:.4f}", 
                lr=f"{lr:.2e}"
            )
            pbar.update(1)

            # ✅ 【修改点】只在 loss 刷新记录时保存，且只保留一个文件
            if current_loss < best_val_loss:
                # 1. 如果之前已经保存过模型，先删掉旧的，释放空间
                if best_model_path is not None and os.path.exists(best_model_path):
                    os.remove(best_model_path)
                
                # 2. 更新最佳记录
                best_val_loss = current_loss
                
                # 3. 保存新模型（使用固定文件名，这样即使不删旧的也会覆盖）
                best_model_path = config.MODELS_DIR / "gpt_best_model.pth"
                torch.save({
                    'iter_num': iter_num,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': current_loss,
                    'lr': lr,
                    'model_config': model_config,
                    'training_config': training_config,
                }, best_model_path)
                
                # 4. 写入日志
                log_file.write(f"[NEW BEST] Iter {iter_num}: Loss = {current_loss:.4f}, LR = {lr:.2e}\n")
                log_file.flush()

    log_file.close()
    print("训练完成！")


if __name__ == "__main__":
    train()