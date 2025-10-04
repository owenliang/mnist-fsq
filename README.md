# FSQ-VAE: Finite Scalar Quantization for Variational Autoencoder

本项目实现了基于PyTorch的FSQ(Finite Scalar Quantization)变分自编码器，用于MNIST手写数字数据集的图像压缩和分类任务。

## 项目介绍

FSQ是一种新型的向量量化方法，通过简单的"四舍五入"操作替代了传统的向量量化方法（如VQ-VAE）。相比传统方法，FSQ具有以下优势：

1. **简化训练过程**：无需平衡码本学习和编码器训练
2. **提高训练稳定性**：避免了梯度估计问题
3. **保持性能**：在图像生成和压缩任务中表现与VQ-VAE相当

## 核心实现

### FSQ模型结构

```python
class MNIST_FSQ(torch.nn.Module):
    def __init__(self, L):
        super().__init__()
        self.L = L  # 量化级别
        # 编码器：将图像编码为潜在表示
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1, out_channels=4, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=4, out_channels=8, kernel_size=4, stride=2, padding=1),
            torch.nn.Sigmoid()  # 将值压缩到[0,1]范围
        ) # 输出形状: (B,C=8,H=7,W=7)
        
        # 解码器：从潜在表示重建图像
        self.decoder = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(in_channels=8, out_channels=4, kernel_size=4, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(in_channels=4, out_channels=1, kernel_size=4, stride=2, padding=1),
            torch.nn.Sigmoid()  # 输出[0,1]范围的图像
        ) # 输出形状: (B,C=1,H=28,W=28)
    
    def encode(self, x):
        # 图像编码
        ze = self.encoder(x) # ze=(B,C=8,H=7,W=7), 值在(0,1)范围内
        # FSQ量化：简单的四舍五入操作
        zq = torch.round(ze * (self.L-1)) # zq=(B,C=8,H=7,W=7), 值在(0,L-1)范围内
        return ze, zq
    
    def forward(self, x): # x: (B,C=1,H=28,W=28)
        # 图像编码和量化
        ze, zq = self.encode(x)
        # 反量化：将离散值重新映射到[0,1]范围
        zq = zq / (self.L-1)
        # 直通估计器：保持梯度流动
        x_recon = self.decoder(ze + (zq - ze).detach()) # x_recon=(B,C=1,H=28,W=28)
        return x_recon
```

### 关键技术点

1. **FSQ量化**：使用`torch.round(ze * (L-1))`将连续潜在表示量化为离散值
2. **直通估计器**：使用`ze + (zq - ze).detach()`保持梯度流动，使得编码器可以正常训练
3. **反量化**：将离散编码重新映射到连续空间进行解码

## 实验结果

### 图像重建效果

模型在MNIST数据集上进行了15个epoch的训练，损失函数值持续下降，表明模型能够有效地学习图像的压缩表示。

### 离散编码应用

通过将8个通道的量化结果组合，我们可以得到每个7x7图像块的离散编码：

```python
def quantize(zq): # zq: (b,c,h,w)
    w = torch.arange(0, zq.shape[1])
    w = torch.pow(L, w).unsqueeze(0).unsqueeze(2).unsqueeze(3).to(zq.device)
    code = torch.sum(zq * w, dim=1)
    return code.int()
```

这种离散编码可以用于下游任务，如分类任务。

### 分类任务表现

基于FSQ模型生成的离散编码，训练了一个MNIST分类器，在测试集上达到了96.68%的准确率，证明了FSQ编码的有效性。

## 项目文件说明

- `fsq.ipynb`: 主要实验代码，包含FSQ模型的实现、训练和评估
- `data/`: MNIST数据集存储目录
- `refs/`: 相关参考文献

## 运行环境

- Python 3.x
- PyTorch
- torchvision
- matplotlib

## 总结

本项目成功实现了FSQ方法，在MNIST数据集上验证了其在图像压缩和分类任务中的有效性。FSQ通过简单的"四舍五入"操作实现了高效的向量量化，避免了传统VQ-VAE的复杂训练过程，为向量量化领域提供了新的思路。