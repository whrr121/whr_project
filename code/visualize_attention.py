"""
注意力权重可视化脚本
生成真实的注意力热力图和其他分析图表
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import argparse
from typing import List, Tuple

# 设置matplotlib参数
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# 导入模块
from tokenizer import JiebaEnTokenizer
from utils import load_dataset, collate_fn
from model.rnn import Seq2SeqRNN


def load_model_and_tokenizer(config_path: str, checkpoint_path: str, model_type: str = 'rnn'):
    """加载模型和分词器"""
    import yaml

    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # 加载词汇表
    with open(cfg["data"]["src_vocab"], "rb") as f:
        src_vocab = pickle.load(f)
    with open(cfg["data"]["tgt_vocab"], "rb") as f:
        tgt_vocab = pickle.load(f)

    tokenizer = JiebaEnTokenizer()
    tokenizer.set_vocab(src_vocab, tgt_vocab)

    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)

    if model_type == 'rnn':
        model = Seq2SeqRNN(
            src_vocab_size=tokenizer.src_vocab_size,
            tgt_vocab_size=tokenizer.tgt_vocab_size,
            embed_size=cfg["model"]["emb_size"],
            hidden_size=cfg["model"]["emb_size"],
            num_layers=cfg["model"].get("enc_layers", 2),
            dropout=cfg["model"].get("dropout", 0.1),
            bidirectional=True,
            pad_id=tokenizer.pad_token_id,
        ).to(device)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, tokenizer, device, cfg


def encode_sentence(sentence: str, tokenizer, device):
    """编码句子为ID序列"""
    src_ids = tokenizer.encode_src(sentence)
    return torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)


def get_attention_weights(model, src_ids, tokenizer, device):
    """获取RNN模型的注意力权重"""
    model.eval()
    src_mask = (src_ids != tokenizer.pad_token_id).unsqueeze(1)

    # 编码
    memory, hidden = model.encode(src_ids, src_mask)

    # 解码
    tgt_token = torch.tensor([[tokenizer.sos_token_id]], dtype=torch.long, device=device)
    attention_weights = []
    src_tokens = [tokenizer.src_id2tok[id.item()] for id in src_ids[0] if id.item() not in (tokenizer.pad_token_id, tokenizer.eos_token_id)]

    current_hidden = hidden
    max_len = 50

    with torch.no_grad():
        for _ in range(max_len):
            current_token = tgt_token[:, -1]
            output, current_hidden, attn_weights = model.decoder.forward_step(
                current_token, current_hidden, memory
            )

            # attn_weights shape: (1, L_src)
            attention_weights.append(attn_weights.cpu().numpy()[0])

            # 预测下一个词
            prob = model.generator(output)
            next_id = prob.argmax(dim=-1).item()

            if next_id == tokenizer.eos_token_id:
                break

            tgt_token = torch.cat([tgt_token, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)

    tgt_tokens = [tokenizer.tgt_id2tok[id.item()] for id in tgt_token[0] if id.item() not in (tokenizer.pad_token_id, tokenizer.eos_token_id)]

    return np.array(attention_weights), src_tokens, tgt_tokens


def plot_attention_heatmap(attention_weights, src_tokens, tgt_tokens, save_path: str, title: str = "注意力权重热力图"):
    """绘制注意力权重热力图"""
    # 过滤特殊token
    src_tokens_filtered = [tok for tok in src_tokens if tok not in ['<pad>', '<sos>', '<eos>', '<unk>']]
    tgt_tokens_filtered = [tok for tok in tgt_tokens if tok not in ['<pad>', '<sos>', '<eos>', '<unk>']]

    # 截取有效部分
    attn = attention_weights[:len(tgt_tokens_filtered), :len(src_tokens_filtered)]

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))

    # 使用imshow绘制热力图
    im = ax.imshow(attn, cmap='Blues', aspect='auto', interpolation='nearest')

    # 设置坐标轴
    ax.set_xticks(range(len(src_tokens_filtered)))
    ax.set_yticks(range(len(tgt_tokens_filtered)))
    ax.set_xticklabels(src_tokens_filtered, rotation=45, ha='right')
    ax.set_yticklabels(tgt_tokens_filtered)

    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('注意力权重', rotation=270, labelpad=20)

    # 设置标题和标签
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('源序列 (中文)', fontsize=12)
    ax.set_ylabel('目标序列 (英文)', fontsize=12)

    # 在每个格子中添加数值
    for i in range(len(tgt_tokens_filtered)):
        for j in range(len(src_tokens_filtered)):
            text = ax.text(j, i, f'{attn[i, j]:.2f}',
                          ha="center", va="center", color="black" if attn[i, j] < 0.5 else "white",
                          fontsize=8)

    plt.tight_layout()

    # 保存
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"热力图已保存到: {save_path}")


def plot_attention_stats(attention_weights_list: List[np.ndarray], save_path: str):
    """绘制注意力权重统计分布"""
    # 收集所有注意力权重
    all_weights = []
    for attn in attention_weights_list:
        all_weights.extend(attn.flatten())

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 分布直方图
    axes[0, 0].hist(all_weights, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Attention Weight Distribution', fontsize=14)
    axes[0, 0].set_xlabel('Weight Value')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 箱线图
    axes[0, 1].boxplot(all_weights, vert=True)
    axes[0, 1].set_title('Attention Weight Boxplot', fontsize=14)
    axes[0, 1].set_ylabel('Weight Value')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 注意力权重范围
    max_lengths = [attn.shape[1] for attn in attention_weights_list]
    max_len = max(max_lengths)
    axes[1, 0].hist(max_lengths, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[1, 0].set_title('Source Sequence Length Distribution', fontsize=14)
    axes[1, 0].set_xlabel('Sequence Length')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. 注意力熵（衡量注意力分散程度）
    entropies = []
    for attn in attention_weights_list:
        # 计算每行的熵
        row_entropies = []
        for row in attn:
            row = row + 1e-9  # 避免log(0)
            row = row / np.sum(row)  # 归一化
            entropy = -np.sum(row * np.log(row))
            row_entropies.append(entropy)
        entropies.append(np.mean(row_entropies))

    axes[1, 1].hist(entropies, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
    axes[1, 1].set_title('Attention Entropy Distribution', fontsize=14)
    axes[1, 1].set_xlabel('Entropy Value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"统计图已保存到: {save_path}")


def analyze_attention_quality(attention_weights, src_tokens, tgt_tokens):
    """分析注意力质量指标"""
    # 过滤特殊token
    src_tokens_filtered = [tok for tok in src_tokens if tok not in ['<pad>', '<sos>', '<eos>', '<unk>']]
    tgt_tokens_filtered = [tok for tok in tgt_tokens if tok not in ['<pad>', '<sos>', '<eos>', '<unk>']]

    attn = attention_weights[:len(tgt_tokens_filtered), :len(src_tokens_filtered)]

    # 1. 对角线注意力强度
    min_len = min(len(tgt_tokens_filtered), len(src_tokens_filtered))
    diagonal_attention = np.mean([attn[i, i] for i in range(min_len)])

    # 2. 注意力集中度（熵的倒数）
    entropies = []
    for row in attn:
        row = row + 1e-9
        row = row / np.sum(row)
        entropy = -np.sum(row * np.log(row))
        entropies.append(entropy)
    avg_entropy = np.mean(entropies)

    # 3. 强对齐比例（注意力>0.5的比例）
    strong_alignments = np.sum(attn > 0.5) / attn.size

    return {
        'diagonal_attention': diagonal_attention,
        'avg_entropy': avg_entropy,
        'strong_alignments': strong_alignments,
        'attn_shape': attn.shape
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="config.yaml", help="配置文件")
    parser.add_argument("--ckpt", required=True, help="模型checkpoint")
    parser.add_argument("--model", default="rnn", help="模型类型")
    parser.add_argument("--output_dir", default="outputs/attention_plots", help="输出目录")
    parser.add_argument("--num_samples", type=int, default=5, help="分析样本数")
    args = parser.parse_args()

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    print("加载模型和分词器...")
    model, tokenizer, device, cfg = load_model_and_tokenizer(args.config, args.ckpt, args.model)

    # 测试句子
    test_sentences = [
        "今天天气很好",
        "我喜欢学习机器学习",
        "人工智能是未来的发展方向",
        "深度学习在自然语言处理中应用广泛",
        "神经网络模仿了人脑的工作方式"
    ]

    print(f"\n开始分析 {len(test_sentences)} 个句子的注意力权重...")

    all_attention_weights = []
    quality_metrics = []

    for i, sentence in enumerate(test_sentences[:args.num_samples]):
        print(f"\n[{i+1}] 分析句子: {sentence}")

        # 编码句子
        src_ids = encode_sentence(sentence, tokenizer, device)

        # 获取注意力权重
        attn_weights, src_tokens, tgt_tokens = get_attention_weights(model, src_ids, tokenizer, device)

        all_attention_weights.append(attn_weights)

        # 分析质量
        quality = analyze_attention_quality(attn_weights, src_tokens, tgt_tokens)
        quality_metrics.append(quality)

        print(f"  源词: {src_tokens}")
        print(f"  目标词: {tgt_tokens}")
        print(f"  对角线注意力: {quality['diagonal_attention']:.3f}")
        print(f"  平均熵: {quality['avg_entropy']:.3f}")
        print(f"  强对齐比例: {quality['strong_alignments']:.3f}")

        # 绘制热力图
        save_path = output_dir / f"attention_heatmap_{i+1}.png"
        title = f"注意力热力图 {i+1}: {sentence[:20]}..."
        plot_attention_heatmap(attn_weights, src_tokens, tgt_tokens, str(save_path), title)

    # 绘制统计图
    print("\n绘制统计图...")
    stats_path = output_dir / "attention_statistics.png"
    plot_attention_stats(all_attention_weights, str(stats_path))

    # 保存质量报告
    report_path = output_dir / "attention_quality_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("注意力质量分析报告\n")
        f.write("=" * 50 + "\n\n")

        for i, (sentence, quality) in enumerate(zip(test_sentences[:args.num_samples], quality_metrics)):
            f.write(f"样本 {i+1}: {sentence}\n")
            f.write(f"  对角线注意力: {quality['diagonal_attention']:.4f}\n")
            f.write(f"  平均熵: {quality['avg_entropy']:.4f}\n")
            f.write(f"  强对齐比例: {quality['strong_alignments']:.4f}\n")
            f.write(f"  注意力矩阵大小: {quality['attn_shape']}\n\n")

        # 平均指标
        avg_diagonal = np.mean([m['diagonal_attention'] for m in quality_metrics])
        avg_entropy = np.mean([m['avg_entropy'] for m in quality_metrics])
        avg_strong = np.mean([m['strong_alignments'] for m in quality_metrics])

        f.write("=" * 50 + "\n")
        f.write("平均质量指标:\n")
        f.write(f"  平均对角线注意力: {avg_diagonal:.4f}\n")
        f.write(f"  平均熵: {avg_entropy:.4f}\n")
        f.write(f"  平均强对齐比例: {avg_strong:.4f}\n")

    print(f"\n分析完成！所有结果保存在: {output_dir}")
    print(f"- 热力图: {output_dir}/attention_heatmap_*.png")
    print(f"- 统计图: {output_dir}/attention_statistics.png")
    print(f"- 质量报告: {output_dir}/attention_quality_report.txt")


if __name__ == "__main__":
    main()
