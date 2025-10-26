# 时空 Transformer 网络（ST-TR）论文笔记

## 一、模型概述

提出了一种新颖的 **时空 Transformer 网络（ST-TR）**，该网络利用 **Transformer 自注意力算子** 来建模 **关节之间的依赖关系**。  
在 ST-TR 模型中：

- **空间自注意力模块（SSA）**：用于理解不同身体部位在帧内的相互作用。  
- **时间自注意力模块（TSA）**：用于建模帧间的相关系数。  

这两个模块结合在一个 **双流网络** 中，在 **NTU-RGB+D 60** 和 **NTU-RGB+D 120** 数据集上均优于使用相同输入数据的现有最先进模型（SOTA）。

---

## 二、与 ST-GCN 的对比

**ST-GCN 特点：**
1. 图结构固定不变；
2. 空间-时间卷积具有局部性（“拍手”动作中，卷积核只能看到局部邻域的节点）。

**ST-TR 的改进目标：**
- 提取 **适应性的低级特征**；
- 通过 **SSA 模块** 建模人类动作中的 **空间交互关系**；
- 通过 **TSA 模块** 建模 **时间交互关系**；
- 捕捉标准卷积因核大小限制而无法获取的 **判别性全局特征**。

---

## 三、空间自注意力模块（SSA）

对于骨架的每个结点 \( i_t \)，首先通过可训练的线性变换处理其特征：

\[
n_i^t \in \mathbb{R}^{C_{in}}
\]

所有结点共享参数：

\[
W_q \in \mathbb{R}^{C_{in} \times d_q}, \quad
W_k \in \mathbb{R}^{C_{in} \times d_k}, \quad
W_v \in \mathbb{R}^{C_{in} \times d_v}
\]

经过线性映射得到：

\[
q_i^t \in \mathbb{R}^{d_q}, \quad
k_i^t \in \mathbb{R}^{d_k}, \quad
v_i^t \in \mathbb{R}^{d_v}
\]

对于每对身体结点 \((i_t, j_t)\)，计算查询-键点积得到注意力权重：

\[
\alpha_{ij}^t = \text{softmax}\left( (q_i^t)^\top k_j^t \right)
\]

权重 \(\alpha_{ij}^t\) 表示结点 \(i\) 与 \(j\) 之间的相关强度。  
最终通过加权求和得到：

\[
\hat{n}_i^t = \sum_j \alpha_{ij}^t v_j^t
\]

从而实现空间依赖关系的自适应建模。

---

## 四、双流网络结构
<img width="1131" height="685" alt="ab41345cd8a979f11d393dc45ab5924e" src="https://github.com/user-attachments/assets/e0d404c9-babb-4bf1-b79b-0d74fa8df97b" />

ST-TR 采用 **双流网络结构**，通过三个残差模块堆叠实现：

\[
H^{l+1} = H^l + \text{TCN}(\text{GCN}(H^l))
\]

在 ST-TR 中，分别构建两个分支：

- **空间-时间流（S-TR）**：  
  先通过 **SSA（空间 Transformer）** 提取帧内特征，再经过 **TCN（时间卷积）** 聚合时间信息。  
  → 实现 **先空间后时间** 的特征融合。

- **时间-空间流（T-TR）**：  
  先通过 **GCN** 聚合空间结构信息，再通过 **TSA（时间 Transformer）** 建模时间动态。  
  → 实现 **先时间后空间** 的对称结构。

这种设计实现了两个维度的 **对称性与融合性**，从空间和时间两方面全面捕捉动作语义。

---

## 五、实验结果

baseline**NTU-RGB+D 60** 和 **NTU-RGB+D 120** ：  
ST-TR 相较于使用相同骨架输入的现有模型（如 ST-GCN、2s-AGCN 等）均取得了更优性能，  
验证了基于自注意力机制的时空建模方法在骨架动作识别中的有效性。

---


