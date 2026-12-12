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

## Linux

在仓库根目录使用 Python 3.11.2 执行 `python3 -B -m unittest discover -s tests -v`。只用标准库。测试覆盖分片对照和有限差分梯度检查。

```sh
docker build -t batch-cadence .
docker run --rm --network none batch-cadence
```
