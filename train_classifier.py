import torch
import config
import time
import torch.nn as nn
from GPTModel import GPTModel
from transformers import AutoTokenizer
from compute_loss_acc import calc_accuracy_loader,calc_loss_loader,calc_loss_batch
from dataset_classifier import SimpleDataset
from torch.utils.data import DataLoader

tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
# 由于GPT2模型没有pad_token_id,使用eos_token_id作为填充标记的ID。
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token

config_params = config.model_config
model = GPTModel(config=config_params)
checkpoint = torch.load(config.MODELS_DIR / 'gpt_best_model.pth',map_location = torch.device('cuda'))   # 加载模型权重
model.load_state_dict(checkpoint['model_state_dict'])  # 将权重加载到模型中

for param in model.parameters():
    param.requires_grad = False  # 冻结模型所有参数，不参与训练

# 替换模型的输出层为适合二分类的线性层
torch.manual_seed(42)  # 设置随机种子，确保结果可复现
num_classes = 2
model.out_head = torch.nn.Linear(
    in_features = config.model_config['emb_dim'],
    out_features = num_classes
)

# 同时为提高性能，但是又不想冻结整个模型，我们可以选择只训练输出层的参数，而冻结其他层的参数。
# 在保障性能和速率的前提下，尽可能去训练更多的参数，以获得更好的性能。
# 为此将最后一行trf层和输出层的final_norm层的参数设置为可训练。
for param in model.trf_layers[-1].parameters():
    param.requires_grad = True  # 只训练最后一层transformer的参数
for param in model.final_norm.parameters():
    param.requires_grad = True  # 训练输出层的参数

def train_classifier_simple(model,train_loader,val_loader,optimizer,device,
                            num_epochs,eval_freq,eval_iter):
    # 初始化跟踪损失列表和可视样本
    train_losses,val_losses,train_accs,val_accs = [],[],[],[]
    examples_seen,global_step = 0,-1

    # Main training loop
    for epoch in range(num_epochs):
        model.train()

        for input_batch,target_batch in train_loader:
            global_step += 1
            input_batch,target_batch = input_batch.to(device),target_batch.to(device)

            optimizer.zero_grad()
            loss = calc_loss_batch(
                input_batch,target_batch,model,device
            )
            loss.backward()
            optimizer.step()

            examples_seen += input_batch.shape[0]

            # 可选评估过程
            if global_step % eval_freq == 0:
                train_loss,val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Epoch {epoch+1}/{num_epochs}, Step {global_step}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # 在每一个epoch结束时进行计算准确率
    # Calculate accuracy after each epoch
    train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
    val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
    print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
    print(f"Validation accuracy: {val_accuracy*100:.2f}%")
    train_accs.append(train_accuracy)
    val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen

def evaluate_model(model,train_loader,val_loader,device,eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
            data_loader = train_loader,
            model = model,
            device = device,
            num_batches = eval_iter
        )
        val_loss = calc_loss_loader(
            data_loader = val_loader,
            model = model,
            device = device,
            num_batches = eval_iter
        )
    model.train()
    return train_loss,val_loss
        

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

model.to(device)
torch.manual_seed(42)  

train_dataset = SimpleDataset(
    data_file = config.PROCESSED_DATA_DIR / 'train.jsonl',
    tokenizer = tokenizer,
    max_length = config.model_config['context_length'],
    padding_token_id = tokenizer.pad_token_id
)
val_dataset = SimpleDataset(
    data_file = config.PROCESSED_DATA_DIR / 'val.jsonl',
    tokenizer = tokenizer,
    max_length = config.model_config['context_length'],
    padding_token_id = tokenizer.pad_token_id
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

start_time = time.time()
torch.manual_seed(42) 

trainable_params = [param for param in model.parameters() if param.requires_grad]   # 只优化可训练的参数，即最后一层transformer和输出层的参数
optimizer = torch.optim.AdamW(
    params = trainable_params,
    lr = config.training_config['learning_rate'],
    weight_decay = config.training_config['weight_decay']
)
num_epochs = 5
train_losses,val_losses,train_accs,val_accs,examples_seen = train_classifier_simple(
    model = model,
    train_loader = train_loader,
    val_loader = val_loader,
    optimizer = optimizer,
    device = device,
    num_epochs = num_epochs,
    eval_freq = 100,  # 每100步评估一次
    eval_iter = 10   # 每次评估使用10个batch
)

end_time = time.time()
execution_time_minutes = (end_time - start_time) / 60
print(f"Training completed in {execution_time_minutes:.2f} minutes.")

