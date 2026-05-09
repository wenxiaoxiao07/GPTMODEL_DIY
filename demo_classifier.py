import torch
import config
from GPTModel import GPTModel
from dataset_classifier import SimpleDataset
from transformers import AutoTokenizer
from demo import generate
from compute_loss_acc import calc_accuracy_loader,calc_loss_loader,calc_loss_batch
from torch.utils.data import DataLoader

tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)


train_dataset = SimpleDataset(
    data_file = config.PROCESSED_DATA_DIR / 'train.jsonl',
    tokenizer = tokenizer,
    max_length = config.model_config['context_length'],
    padding_token_id = tokenizer.pad_token_id
)
print(f'训练集样本数量: {len(train_dataset)}')
print(f"训练样本的百分位长度: {train_dataset._percentile_longest_encoded_length()}")

text_2 = (
    "Is the following text 'spam'? Answer with 'yes' or 'no':"
    " 'You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award.'"
)

token_ids = generate(
    model = GPTModel(config=config.model_config),
    input_ids = tokenizer(text_2, return_tensors="pt")['input_ids'],
    max_new_tokens = 20,
    context_size = config.model_config['context_length']
)
print(f"输入文本: {text_2}")
print(f"生成文本: {tokenizer.decode([token_id.item() for token_id in token_ids[0]])}")


tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
config_params = config.model_config
model = GPTModel(config=config_params)
checkpoint = torch.load(config.MODELS_DIR / 'gpt_best_model.pth',map_location = torch.device('cuda'))   # 加载模型权重
model.load_state_dict(checkpoint['model_state_dict'])  # 将权重加载到模型中

print(f"检查模型结构：\n")
print(model)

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

# 暂时测试一下模型的输出维度是否正确，应该是(batch_size, seq_len, num_classes)
inputs = tokenizer.encode("Do you have time")
inputs = torch.tensor(inputs).unsqueeze(0)
print("Inputs:", inputs)
print("Inputs dimensions:", inputs.shape) # shape: (batch_size, num_tokens)

with torch.no_grad():
    outputs = model(inputs)
print("Outputs:\n", outputs)
print("Outputs dimensions:", outputs.shape) # shape: (batch_size, num_tokens, num_classes)

# 注意力机制，每一个输入的token会和其他的每一个token进行连接
# 因果注意力掩码，确保每一个token只能看到它之前的token
# 基于以上两者的处理之后，最后的一个token会包含之前的所有token的信息
# 因此我们只需要取最后一个token的输出，来进行分类任务的预测。
print(f'Last output token: {outputs[0, -1, :]}')  # 打印最后一个token的输出，应该是一个长度为num_classes的向量

# 得到了最后一个token的输出之后，我们就可以通过softmax函数将其转换为
# 概率分布，来进行分类任务的预测。
probas = torch.softmax(outputs[0, -1, :], dim=-1)
res = torch.argmax(probas)
print(f"类别标签：{res.item()}，概率分布：{probas}")

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

model.to(device)
torch.manual_seed(42)  

# 由于GPT2模型没有pad_token_id,使用eos_token_id作为填充标记的ID。
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token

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
test_dataset = SimpleDataset(
    data_file = config.PROCESSED_DATA_DIR / 'test.jsonl',
    tokenizer = tokenizer,
    max_length = config.model_config['context_length'],
    padding_token_id = tokenizer.pad_token_id
)


train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=100)
val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=100)
test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=100)

print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")

with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device, num_batches=100)
    val_loss = calc_loss_loader(val_loader, model, device, num_batches=100)
    test_loss = calc_loss_loader(test_loader, model, device, num_batches=100)

print(f"Training loss: {train_loss:.4f}")
print(f"Validation loss: {val_loss:.4f}")
print(f"Test loss: {test_loss:.4f}")