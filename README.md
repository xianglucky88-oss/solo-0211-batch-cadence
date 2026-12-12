# Batch Cadence

给分片训练与数值对齐提供 CPU 参考实现。全局归约与样本梯度计算各有独立模块，样本型目标按输入归属返回 worker 梯度。输入是内存中的分片映射，可用于模拟不同 worker 分布。

```python
from batch_cadence.cross_entropy import cross_entropy
from batch_cadence.examples import Example

loss, gradients = cross_entropy({
    'worker-0': [Example('s0', (2.0, -1.0), 0, 3.0)],
    'worker-1': [Example('s1', (0.0, 1.0), 1)],
}, smoothing=0.1)
print(loss, gradients['worker-0']['s0'])
```

| 目标族 | 入口模块 |
| --- | --- |
| 交叉熵、Focal、蒸馏、Brier | `cross_entropy`、`focal`、`distillation`、`calibration` |
| 分割 Dice、去相关、余弦对比 | `dice`、`decorrelation`、`metric_loss` |
| 分组排序、掩码 Token 损失、专家负载、分位训练 | `ranking`、`token_loss`、`expert_balance`、`quantiles` |

带样本 ID 的入口要求 ID 全局唯一。依赖浮点计算的入口要求输入和中间值处于可表示范围。无有效权重的加权损失返回零损失和对应的零梯度。Dice 和协方差类目标用整个批次的统计量，保留输入分片内的位置。

## 跨分片监督对比损失

```python
from batch_cadence.contrastive import supervised_contrastive
from batch_cadence.contrastive_rows import ContrastiveRow

loss, gradients = supervised_contrastive({
    'worker-0': [ContrastiveRow('a', 'cat', (1.0, 0.5), weight=2)],
    'worker-1': [ContrastiveRow('b', 'cat', (0.8, 0.4)),
                 ContrastiveRow('c', 'dog', (-1.0, 1.0))],
}, temperature=0.1, block_size=2)
```

每个锚点从全部分片取同标签正样本，其余样本均进入 softmax 分母，自身排除。锚点必须有正样本且权重大于零。零权和无正样本的行仍可作为候选，梯度按原始输入归属返回，并经过 L2 归一化反传。无有效锚点时返回零损失和各行的零梯度。温度需为有限数且至少为 `1e-12`，向量需为等维的有限非零向量，梯度超出有限浮点范围时抛出 `ValueError`。

对 `N` 行 `D` 维向量及 `A` 个有效锚点，归一化、稳定排序和两遍配对计算耗时 `O(ND + N log N + AND)`。分块 log-sum-exp 计算全局分母，第二遍累积锚点和候选两侧的梯度。除输入外使用 `O(ND + B)` 空间，`B` 为块宽与 `N` 中的较小者。

## Linux

在仓库根目录使用 Python 3.11.2 执行 `python3 -B -m unittest discover -s tests -v`。只用标准库。测试覆盖分片对照和有限差分梯度检查。

```sh
docker build -t batch-cadence .
docker run --rm --network none batch-cadence
```
