# 空间可变核驱动的荧光光源重建网络技术文档  

（基于扩散近似与统计平均的散射建模）  

## 1. 网络概述  

### 1.1 核心目标  

从多视图体表荧光图像中重建体内去散射光源分布，无需真实体内光源标签，仅依赖可观测的体表荧光和组织先验信息（如散射/吸收系数）。  

### 1.2 核心思想  

通过数据驱动的空间可变散射核（PSF）建模多次散射的统计效应，利用“合成域校准核参数+真实域光度闭环监督”实现无监督重建，核心公式：  
$$ I_{\text{obs}} \approx H_\phi \otimes F_{\text{int}} + \epsilon $$  
其中，$H_\phi$ 为空间可变散射核，$F_{\text{int}}$ 为去散射光源，$\otimes$ 为空间可变卷积，$\epsilon$ 为噪声。  

## 2. 网络整体架构  

网络由 **3大模块** 组成，训练分 **2个阶段**，整体流程如图1所示：  

```  
输入：多视图体表荧光I_obs + 三维组织参数μ(r)  
├─ 模块1：组织参数预处理 → 平均统计参数Θ(x)  
├─ 模块2：空间可变核预测器 → 散射核H_φ(x)  
└─ 模块3：光源重建与闭环监督 → 去散射光源F_int  
       └─ 输出：F_int（体内光源分布）  
```  

## 3. 模块详细设计  

### 3.1 模块1：组织参数预处理  

#### 3.1.1 功能  

将三维组织参数转化为“光源-体表区域”的统计平均参数，捕捉散射的宏观规律。  

#### 3.1.2 输入  

- 三维组织参数体数据 $\mu(\mathbf{r}) = (\mu_a(\mathbf{r}), \mu_s(\mathbf{r}), g(\mathbf{r}))$  
  - $\mu_a$：吸收系数（mm⁻¹）  
  - $\mu_s$：散射系数（mm⁻¹）  
  - $g$：各向异性因子（0~1）  
- 光源深度初始估计 $z_s$（由多视图几何或后续模块预测）  

#### 3.1.3 关键步骤  

1. **扩散参数转换**  
   逐体素计算扩散系数 $D$ 和有效衰减系数 $\mu_{\text{eff}}$（基于扩散近似）：  
   $$ D(\mathbf{r}) = \frac{1}{3\left(\mu_a(\mathbf{r}) + \mu_s'(\mathbf{r})\right)}, \quad \mu_s'(\mathbf{r}) = \mu_s(\mathbf{r}) \cdot (1 - g(\mathbf{r})) $$  
   $$ \mu_{\text{eff}}(\mathbf{r}) = \sqrt{3 \cdot \mu_a(\mathbf{r}) \cdot \left(\mu_a(\mathbf{r}) + \mu_s'(\mathbf{r})\right)} $$  

2. **高斯加权平均**  
   对每个体表点 $x$（图像像素），以“光源到 $x$ 的投影直线”为中心，计算加权平均参数：  
   - 权重函数：$w(\mathbf{r}) = \exp\left(-\frac{|\mathbf{r} - \mathbf{r}_{\text{line}}|^2}{2\sigma^2}\right)$，其中 $\sigma = k \cdot z_s$（$k$ 为比例系数，建议0.3~0.5）  
   - 平均参数：  
     $$ \bar{D}(x) = \frac{\int w(\mathbf{r}) \cdot D(\mathbf{r}) d\mathbf{r}}{\int w(\mathbf{r}) d\mathbf{r}}, \quad \bar{\mu}_{\text{eff}}(x) = \frac{\int w(\mathbf{r}) \cdot \mu_{\text{eff}}(\mathbf{r}) d\mathbf{r}}{\int w(\mathbf{r}) d\mathbf{r}} $$  

3. **输出**  
   统计参数向量 $\Theta(x) = (\bar{D}(x), \bar{\mu}_{\text{eff}}(x), z_s, t(x))$，其中 $t(x)$ 为组织类型编码（如肌肉/脂肪的one-hot向量）。  

### 3.2 模块2：空间可变核预测器  

#### 3.2.1 功能  

基于统计参数 $\Theta(x)$ 预测随体表位置变化的散射核 $H_\phi(x)$，刻画“光源→体表荧光”的散射映射。  

#### 3.2.2 网络结构  

- **主干网络**：轻量CNN（编码器+全连接层）  
  - 编码器：3层卷积（ kernel=3×3, stride=1, 通道数[16,32,64]），提取 $\Theta(x)$ 的空间特征  
  - 全连接层：2层（64→128→$P$），输出核参数 $P$  

- **核参数化**：分离式高斯混合核（兼顾效率与各向异性）  
  每个核由 $K$ 个高斯分量组成（建议 $K=2$）：  
  $$ H_\phi(x; \mathbf{p}) = \sum_{i=1}^K a_i(x) \cdot \mathcal{N}\left(0; \sigma_{x,i}(x), \sigma_{y,i}(x), \theta_i(x)\right) $$  
  其中，参数向量 $\mathbf{p} = \{a_i, \sigma_{x,i}, \sigma_{y,i}, \theta_i\}$，且：  
  - $a_i$：混合权重（非负，和为1）  
  - $\sigma_{x,i}, \sigma_{y,i}$：x/y方向弥散半径  
  - $\theta_i$：旋转角度（刻画各向异性）  

- **物理约束层**  
  - 非负性：$a_i = \text{Softplus}(a_i')$，$\sigma_{x,i}, \sigma_{y,i} = \text{Softplus}(\sigma_{x,i}'), \text{Softplus}(\sigma_{y,i}')$  
  - 归一化：$a_i = a_i / \sum_{j=1}^K a_j$  
  - 带宽约束：$\sigma_{x,i} \geq c \cdot \sqrt{\bar{D} \cdot z_s}$（$c$ 为常数，建议0.1）  

#### 3.2.3 输入/输出  

- 输入：$\Theta(x)$（统计参数，维度：$H \times W \times 4$，$H/W$ 为图像高/宽）  
- 输出：核参数 $\mathbf{p}$（维度：$H \times W \times 4K$，$K=2$ 时为 $H \times W \times 8$）  

### 3.3 模块3：光源重建与闭环监督  

#### 3.3.1 功能  

预测去散射光源 $F_{\text{int}}$，并通过“核卷积→光度一致性”约束其合理性。  

#### 3.3.2 光源重建子模块  

- **网络结构**：3D U-Net（适用于3D光源重建）  
  - 编码器：4层3D卷积（kernel=3×3×3, stride=2，通道数[32,64,128,256]）  
  - 解码器：4层反卷积，融合编码器特征  
  - 输出层：1×1×1卷积 + Softplus激活（确保非负）  
- **输入**：多视图荧光融合特征（通过Transformer交叉注意力融合，维度：$D \times H \times W \times C$，$D$ 为深度维度）  
- **输出**：3D去散射光源 $F_{\text{int}}$（维度：$D \times H \times W$）  

#### 3.3.3 空间可变卷积子模块  

- **操作**：将 $F_{\text{int}}$ 与 $H_\phi(x)$ 卷积，模拟散射过程：  
  对 $F_{\text{int}}$ 的每个体素 $(d, h, w)$，投影到体表点 $x=(h,w)$，调用 $H_\phi(x)$ 进行2D卷积，累加得到 $I_{\text{hat}}$。  
- **输出**：预测的体表荧光 $I_{\text{hat}}$（维度：$H \times W$）  

#### 3.3.4 损失函数  

1. **合成域损失**（预训练阶段）  
   $$ \mathcal{L}_{\text{synth}} = \mathcal{L}_{\text{photo}} + \lambda_1 \cdot \mathcal{L}_{\text{reg}} $$  
   - 光度损失：$\mathcal{L}_{\text{photo}} = \|I_{\text{hat}} - I_{\text{MC}}\|_2^2$（$I_{\text{MC}}$ 为MC模拟的体表荧光）  
   - 正则损失：$\mathcal{L}_{\text{reg}} = \sum |a_i - 1/K| + \sum (\sigma_{x,i} - \sigma_{y,i})^2$（约束核的平滑性）  

2. **真实域损失**（微调阶段）  
   $$ \mathcal{L}_{\text{real}} = \mathcal{L}_{\text{photo}}' + \lambda_2 \cdot \mathcal{L}_{\text{sparse}} + \lambda_3 \cdot \mathcal{L}_{\text{TV}} $$  
   - 光度损失：$\mathcal{L}_{\text{photo}}' = \|I_{\text{hat}} - I_{\text{real}}\|_2^2$（$I_{\text{real}}$ 为真实体表荧光）  
   - 稀疏损失：$\mathcal{L}_{\text{sparse}} = \|F_{\text{int}}\|_1$（约束光源集中）  
   - 总变分损失：$\mathcal{L}_{\text{TV}} = \sum |\nabla F_{\text{int}}|$（约束光源平滑，避免伪峰）  

## 4. 训练流程  

### 4.1 阶段1：合成域预训练（校准核预测器）  

- **数据**：MC模拟生成的样本 $\{(\mu_{\text{sim}}, F_{\text{MC}}, I_{\text{MC}})\}$（10⁵~10⁶样本）  
- **训练对象**：模块1（组织参数预处理）、模块2（核预测器）  
- **优化器**：Adam，学习率1e-4，批量大小32，训练50~100 epoch  
- **目标**：最小化 $\mathcal{L}_{\text{synth}}$，确保 $H_\phi \otimes F_{\text{MC}} \approx I_{\text{MC}}$  

### 4.2 阶段2：真实域微调（优化光源重建）  

- **数据**：真实实验样本 $\{(\mu_{\text{real}}, I_{\text{real}})\}$（10³~10⁴样本）  
- **训练对象**：模块3（光源重建子模块），模块2参数冻结或小学习率微调（1e-5）  
- **优化器**：Adam，学习率5e-5，批量大小16，训练30~50 epoch  
- **目标**：最小化 $\mathcal{L}_{\text{real}}$，确保 $H_\phi \otimes F_{\text{int}} \approx I_{\text{real}}$  

## 5. 推理流程  

1. 输入：真实多视图荧光 $I_{\text{real}}$ + 三维组织参数 $\mu_{\text{real}}$  
2. 模块1：计算统计参数 $\Theta(x)$  
3. 模块2：预测空间可变核 $H_\phi(x)$  
4. 模块3：光源重建子模块输出 $F_{\text{int}}$  
5. 输出：$F_{\text{int}}$（体内去散射光源分布）  

## 6. 关键参数设置建议  

| 参数                | 建议值          | 说明                          |  
|---------------------|-----------------|-------------------------------|  
| 高斯权重 $\sigma$   | $0.3 \cdot z_s$ | 随光源深度自适应，平衡局部与全局 |  
| 混合核数量 $K$      | 2               | 兼顾各向异性与计算效率        |  
| 损失权重 $\lambda_1$| 1e-2            | 核正则强度                    |  
| 损失权重 $\lambda_2$| 1e-3            | 光源稀疏性强度                |  
| 损失权重 $\lambda_3$| 5e-4            | 光源平滑性强度                |  

## 7. 评估指标  

- **定量指标**：  
  - 光源定位误差（3D距离，mm）  
  - 光源强度误差（MAE）  
  - 光度一致性误差（$\|I_{\text{hat}} - I_{\text{real}}\|_2^2$）  
- **定性指标**：  
  - 重建光源的视觉集中性（是否无伪峰）  
  - 多视图一致性（不同视图重建结果的空间对齐度）  

该网络通过物理启发的统计建模与数据驱动结合，在无真实光源标签的情况下实现高精度重建，适合生物荧光成像、光声成像等场景。
