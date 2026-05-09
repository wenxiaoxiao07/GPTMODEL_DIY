import torch
import config
from GPTModel import GPTModel

# 生成文本
def generate(model,input_ids,max_new_tokens,context_size):
    # input_ids shape: [batch_size, num_tokens]
    for _ in range(max_new_tokens):
        # 如果当前上下文超过了支持的上下文大小，则对其进行截断：例如如果context_size=1024，当前输入是1025个token，那么我们就只保留最后的1024个token
        idx_cond = input_ids[:,-context_size:]

        # 获取预测
        with torch.no_grad():
            logits = model(idx_cond)  # shape: [batch_size, seq_len, vocab_size]
            logits = logits[:,-1,:]  # 取最后一个token的预测，shape: [batch_size, vocab_size]
            probs = torch.softmax(logits, dim=-1)  # 转换为概率分布
            idx_next = torch.argmax(probs, dim=-1, keepdim=True)  # 取概率最高的token，shape: [batch_size, 1]
            input_ids = torch.cat((input_ids, idx_next), dim=-1)  # 将预测的token添加到输入中
    return input_ids


# 示例1：
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)

config_params = config.model_config
model = GPTModel(config=config_params)
checkpoint = torch.load(config.MODELS_DIR / 'gpt_best_model.pth',map_location = torch.device('cuda'))   # 加载模型权重
model.load_state_dict(checkpoint['model_state_dict'])  # 将权重加载到模型中

model.eval()  # 设置模型为评估模式

test_texts = [
    "Once upon a time,",
    "The sun rises in",
    "A little cat sat",
]

for text in test_texts:
    encoded = tokenizer(text, return_tensors="pt")
    out = generate(model, encoded['input_ids'], 
                   max_new_tokens=30, 
                   context_size=config_params['context_length'])
    print(f"输入: {text}")
    print(f"输出: {tokenizer.decode(out[0])}")
    print("-" * 60)
