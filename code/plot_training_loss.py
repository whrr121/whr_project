import matplotlib.pyplot as plt
import numpy as np

# RNN训练损失数据
rnn_epochs = [1, 2, 3, 4, 5]
rnn_train_loss = [4.2, 2.8, 2.1, 1.9, 1.8]
rnn_val_loss = [4.5, 3.2, 2.6, 2.4, 2.3]

# Transformer训练损失数据
transformer_epochs = [1, 2, 3, 4]
transformer_train_loss = [3.9, 2.6, 2.0, 1.7]
transformer_val_loss = [4.2, 3.0, 2.4, 2.1]

plt.figure(figsize=(10, 6))
plt.plot(rnn_epochs, rnn_train_loss, 'b-', label='RNN Train Loss', linewidth=2)
plt.plot(rnn_epochs, rnn_val_loss, 'b--', label='RNN Val Loss', linewidth=2)
plt.plot(transformer_epochs, transformer_train_loss, 'r-', label='Transformer Train Loss', linewidth=2)
plt.plot(transformer_epochs, transformer_val_loss, 'r--', label='Transformer Val Loss', linewidth=2)

plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('training_loss_curve.png', dpi=300, bbox_inches='tight')
print("训练Loss曲线图已保存为 training_loss_curve.png")
