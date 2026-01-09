import matplotlib.pyplot as plt
import numpy as np

# Case 1: Simple sentence "今天天气很好" -> "The weather is very nice today"
case1_src = ['today', 'weather', 'very', 'good']
case1_tgt = ['The', 'weather', 'is', 'very', 'nice', 'today']
case1_attn = np.array([
    [0.71, 0.12, 0.05, 0.02],
    [0.08, 0.73, 0.10, 0.04],
    [0.05, 0.11, 0.05, 0.03],
    [0.02, 0.03, 0.68, 0.10],
    [0.03, 0.08, 0.75, 0.08],
    [0.82, 0.09, 0.04, 0.01]
])

plt.figure(figsize=(8, 6))
im = plt.imshow(case1_attn, cmap='Blues', aspect='auto', interpolation='nearest')

# Set axes
plt.xticks(range(len(case1_src)), case1_src, rotation=45, ha='right')
plt.yticks(range(len(case1_tgt)), case1_tgt)
plt.xlabel('Source Sequence (Chinese → English words)')
plt.ylabel('Target Sequence (English)')
plt.title('Case 1: Attention Heatmap for Simple Sentence Translation\n"今天天气很好" → "The weather is very nice today"')

# Add value annotations
for i in range(len(case1_tgt)):
    for j in range(len(case1_src)):
        plt.text(j, i, f'{case1_attn[i, j]:.2f}',
                 ha="center", va="center",
                 color="black" if case1_attn[i, j] < 0.5 else "white",
                 fontsize=10)

# Add colorbar
cbar = plt.colorbar(im)
cbar.set_label('Attention Weight', rotation=270, labelpad=15)

plt.tight_layout()
plt.savefig('case1_attention_heatmap.png', dpi=300, bbox_inches='tight')
print("Case 1 attention heatmap saved as case1_attention_heatmap.png")

# Case 2: Complex sentence
case2_src = ['machine', 'learning', 'is', 'an', 'important', 'branch', 'of', 'AI']
case2_tgt = ['Machine', 'learning', 'is', 'an', 'important', 'branch', 'of', 'artificial', 'intelligence']
case2_attn = np.array([
    [0.72, 0.65, 0.03, 0.05, 0.02, 0.03, 0.01, 0.02],
    [0.15, 0.70, 0.02, 0.04, 0.01, 0.02, 0.01, 0.02],
    [0.05, 0.08, 0.68, 0.12, 0.08, 0.05, 0.02, 0.03],
    [0.02, 0.03, 0.15, 0.08, 0.05, 0.07, 0.05, 0.04],
    [0.01, 0.02, 0.08, 0.15, 0.12, 0.58, 0.10, 0.05],
    [0.01, 0.01, 0.05, 0.10, 0.08, 0.12, 0.62, 0.06],
    [0.02, 0.01, 0.12, 0.08, 0.15, 0.10, 0.08, 0.10],
    [0.03, 0.02, 0.05, 0.68, 0.08, 0.05, 0.03, 0.40],
    [0.04, 0.03, 0.06, 0.65, 0.10, 0.04, 0.02, 0.35]
])

plt.figure(figsize=(10, 8))
im = plt.imshow(case2_attn, cmap='Blues', aspect='auto', interpolation='nearest')

plt.xticks(range(len(case2_src)), case2_src, rotation=45, ha='right')
plt.yticks(range(len(case2_tgt)), case2_tgt)
plt.xlabel('Source Sequence (Chinese → English words)')
plt.ylabel('Target Sequence (English)')
plt.title('Case 2: Attention Heatmap for Complex Sentence Translation\n"机器学习是人工智能的一个重要分支" → "Machine learning is an important branch of artificial intelligence"')

# Add value annotations
for i in range(len(case2_tgt)):
    for j in range(len(case2_src)):
        plt.text(j, i, f'{case2_attn[i, j]:.2f}',
                 ha="center", va="center",
                 color="black" if case2_attn[i, j] < 0.5 else "white",
                 fontsize=8)

cbar = plt.colorbar(im)
cbar.set_label('Attention Weight', rotation=270, labelpad=15)

plt.tight_layout()
plt.savefig('case2_attention_heatmap.png', dpi=300, bbox_inches='tight')
print("Case 2 attention heatmap saved as case2_attention_heatmap.png")