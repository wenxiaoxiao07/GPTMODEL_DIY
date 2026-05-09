import os
import json
import random
import csv
import config

def preprocess_data(raw_data_path, processed_data_path, format_type='LLM'):
    """预处理原始数据，保存为模型训练所需的格式。"""
    os.makedirs(os.path.dirname(processed_data_path), exist_ok=True)
    
    stats = {'total': 0, 'positive': 0, 'negative': 0, 'skipped': 0}
    
    with open(raw_data_path, 'r', encoding='utf-8') as f_in, \
         open(processed_data_path, 'w', encoding='utf-8') as f_out:
        
        reader = csv.reader(f_in)
        for idx, row in enumerate(reader):
            if not row:
                continue
            
            # 跳过表头
            if idx == 0 and row[0].isdigit() is False:
                print("检测到表头，已跳过")
                continue

            if len(row) != 2:
                print(f"跳过格式错误的行 {idx}: {str(row)[:50]}...")
                stats['skipped'] += 1
                continue
            
            label, text = row[0], row[1]
            text = text.replace('\n', ' ').replace('\r', ' ').strip()
            
            stats['total'] += 1
            if label == '1':
                stats['positive'] += 1
            elif label == '0':
                stats['negative'] += 1
            
            if format_type.upper() == 'BERT':
                data = {'label': int(label), 'text': text}
            elif format_type.upper() == 'LLM':
                data = {
                    "instruction": "请判断这段酒店评论的情感倾向（1表示正面，0表示负面）",
                    "input": text,
                    "output": label
                }
            else:
                raise ValueError(f"不支持的格式类型: {format_type}")
            
            f_out.write(json.dumps(data, ensure_ascii=False) + '\n')
    
    if stats['total'] > 0:
        print(f"\n数据预处理完成，共计: {stats['total']} 条")
        print(f"  正面: {stats['positive']} 条 ({stats['positive']/stats['total']*100:.1f}%)")
        print(f"  负面: {stats['negative']} 条 ({stats['negative']/stats['total']*100:.1f}%)")
    else:
        print("警告：未处理任何有效数据，请检查原始文件格式！")
        
    if stats['skipped'] > 0:
        print(f"  跳过格式错误: {stats['skipped']} 条")


def split_data(processed_data_path, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    将数据划分为训练集、验证集和测试集
    
    Args:
        processed_data_path: 预处理后的数据文件路径
        output_dir: 输出目录
        train_ratio: 训练集比例（默认 0.7）
        val_ratio: 验证集比例（默认 0.15）
        test_ratio: 测试集比例（默认 0.15）
    """
    # 验证比例之和是否为 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        f"比例之和必须为 1，当前为 {train_ratio + val_ratio + test_ratio}"
    
    random.seed(42)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(processed_data_path, 'r', encoding='utf-8') as f_in:
        data = f_in.readlines()
    
    random.shuffle(data)
    
    # 计算划分点
    total = len(data)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    # 保存三个数据集
    train_path = os.path.join(output_dir, 'train.jsonl')
    val_path = os.path.join(output_dir, 'val.jsonl')
    test_path = os.path.join(output_dir, 'test.jsonl')
    
    with open(train_path, 'w', encoding='utf-8') as f:
        f.writelines(train_data)
    
    with open(val_path, 'w', encoding='utf-8') as f:
        f.writelines(val_data)
    
    with open(test_path, 'w', encoding='utf-8') as f:
        f.writelines(test_data)
    
    print(f"\n数据划分完成！")
    print(f"  训练集: {len(train_data):>5} 条 ({len(train_data)/total*100:.1f}%) -> {train_path}")
    print(f"  验证集: {len(val_data):>5} 条 ({len(val_data)/total*100:.1f}%) -> {val_path}")
    print(f"  测试集: {len(test_data):>5} 条 ({len(test_data)/total*100:.1f}%) -> {test_path}")


if __name__ == "__main__":
    raw_data_path = config.RAW_DATA_DIR / 'ChnSentiCorp_htl_all.csv'
    processed_data_dir = config.PROCESSED_DATA_DIR
    processed_all_data_path = os.path.join(processed_data_dir, 'processed_all.jsonl')
    
    # 预处理
    preprocess_data(raw_data_path, processed_all_data_path, format_type='LLM')
    
    # 划分数据集（70% 训练，15% 验证，15% 测试）
    split_data(processed_all_data_path, processed_data_dir, 
               train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)