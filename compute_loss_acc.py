# 计算分类准确率，在给数据集中的文本输入和对应的标签上进行评估。

# 直接评估全部数据速度会较慢，所以进行一个抽样测评
import torch

def calc_accuracy_loader(data_loader,model,device,num_batches=None):
    model.eval()  # 设置模型为评估模式
    correct_predictions,num_samples = 0,0


    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i,(input_batch,target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch,target_batch = input_batch.to(device),target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:,-1,:]  # 取最后一个token的预测，shape: [batch_size, num_classes]
            predictions = torch.argmax(logits, dim=-1)  # 取概率最高的类别，shape: [batch_size]

            num_samples += predictions.shape[0] # 累加样本数量，累加一个batch的样本数量
            correct_predictions += (predictions == target_batch).sum().item() # 累加正确预测的数量，累加一个batch中正确预测的数量
        else:
            break
    
    return correct_predictions / num_samples 

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]  # Logits of last output token
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # Reduce the number of batches to match the total number of batches in the data loader
        # if num_batches exceeds the number of batches in the data loader
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches