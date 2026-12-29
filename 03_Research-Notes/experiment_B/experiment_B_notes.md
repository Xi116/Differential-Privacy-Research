# 实验 B：二阶 Taylor 最优参数的纯 ε-DP 输出扰动

本扩展**没有修改**上游 `main_label.py`、`main_sample.py`、`utils.py` 或数据文件。新增实现位于
`experiment_framework/`，入口为 `run_experiment_b.py`。

## 1. 与原项目的核验结论

- 原项目通过 `--path` 拼接 `dataset.csv/json`，默认 `./dataset/`；从其他工作目录运行会找不到数据。本入口使用 `pathlib.Path`，示例要求在项目根目录运行。
- 原 `utils.load_dataset` 使用随数据附带 JSON 中的逐列 min/max 做缩放。除非能独立证明这些值在收集前已经公开固定，否则它们不能用于全局 DP 证明。本实现不读取这些 JSON。
- 原 `main_sample.py` 的 sklearn 模型包含默认截距，但后续手写 `X @ w_dp` 丢失了截距；其敏感度 `2*d/(n*C)` 也没有覆盖完整 `(b,w)`。实验 B 不复用该路径。
- 本实现把正则化写成明确的平均目标 `mean(loss)+lambda/2*||w||²`。若比较采用“损失求和 + `||w||²/(2C)`”的实现，等价关系是 `lambda=1/(n*C)`；必须先核对对方库的目标归一化，不能仅按参数名称互换。

## 2. 目标函数与稳定求解

令 `z=(1,x)`、`theta=(b,w)`，在 `theta0=0` 对二项逻辑损失作二阶展开：

```text
ell_2(theta;z,y) = log(2) + (1/2-y) z^T theta + (z^T theta)^2/8
F_D(theta) = (1/n) sum_i ell_2(theta;z_i,y_i) + lambda/2 ||w||_2^2
```

因此

```text
g_D = (1/n) sum_i (1/2-y_i)z_i
H_D = (1/(4n)) sum_i z_i z_i^T + lambda diag(0,I_d)
theta* = solve(H_D, -g_D)
```

截距存在且不正则化。代码用 Cholesky 分解和线性求解，不计算显式逆。

## 3. 严格的替换邻接敏感度上界

前提是固定样本数 `n`、替换一条完整 `(x,y)` 记录、`y∈{0,1}`，且公开预处理后
`x∈[0,1]^d`。记 `R=sqrt(d)`、`Z=sqrt(d+1)`。对任意数据集，Jensen 不等式给出 Hessian
的统一强凸下界。令

```text
tau = lambda + (1+R^2)/4
mu  = (lambda/2) / (tau + sqrt(tau^2-lambda)) > 0
```

即使截距不正则化，`lambda>0` 与每条增广向量固定的截距 1 仍保证整体正定。进一步，

```text
||theta*(D)||_2 <= T = Z/(2mu)
Delta_2 <= [Z + (Z^2 T)/2] / (n mu)
Delta_1 <= sqrt(d+1) Delta_2
```

这是数据无关的全局上界，不使用样本 Hessian 最小特征值，也不使用样本 min/max。机制对完整
`theta=(b,w)` 的每个坐标加入相互独立的 `Laplace(0, Delta_1/epsilon)`，所以满足纯
`epsilon`-DP。该界以严谨为优先，可能非常保守。

## 4. 公开边界与预处理

边界文件必须声明 `boundary_type: public_domain_contract` 并给出独立来源。加载器先验证原始值，
再按这些公开常量仿射变换到 `[0,1]`。超界时直接失败，不会从数据重新估计或悄悄扩大范围。

随包只提供 `Synth.public.json`：它把合成实验的 `[0,1]` 输入域作为外部实验契约，而非从 CSV/JSON 求极值。
但原项目没有附生成器或独立数据字典，因此正式宣称 DP 前仍须由数据所有者确认该契约确在看数据前固定；
仅仅观察到 CSV 落在 `[0,1]` 内不构成公开边界的证明。
IHDP、ACIC、Lalonde 没有可信的独立公开边界，因此本包刻意不提供可直接运行的配置；请依据数据字典、
收集协议或预注册裁剪阈值填写 `TEMPLATE.public.json`。原始随数据 JSON 不应直接改名冒充公开边界。

## 5. 运行

在项目根目录：

```powershell
python -m pip install -r requirements-experiment-b.txt
python tests/run_tests.py
# 可选：已安装 pytest 时，也可运行 python -m pytest -q
python run_experiment_b.py --data dataset/Synth.csv --bounds public_bounds/Synth.public.json `
  --epsilons 0.5,1,2,4,8 --seeds 0,1,2,3,4 --lambda-reg 1.0 `
  --output experiment_b_output
```

输出为统一长表 `experiment_b_results.csv` 和 `run_config.json`。拆分是随机种子驱动、固定大小、
与标签无关的随机排列，避免把私有标签用于分层选择。后续 A、C 可接入相同配置、拆分、指标与结果列。

## 6. 风险与限制

1. 这里保护的是训练后发布的 `theta`。在私有测试集上计算并**发布** AUC、准确率或 log loss 仍会泄露，
   必须使用公开测试集或另行分配隐私预算；当前结果指标只适合内部实验分析。
2. 输出扰动的严格全局界会随维度增大、`lambda` 变小而迅速恶化，实用精度可能很差；这不是实现错误。
3. Taylor 近似是替代目标，并不等于精确逻辑回归。强噪声下概率可能饱和。
4. 机制假设固定 `n` 的替换邻接；增删邻接需要重新推导，不能复用当前尺度。
5. ε、λ、特征域、拆分比例与随机种子应在查看私有结果前固定。重复试验若逐个发布模型，需要按组合定理累计预算。
6. 本次只实现 B；没有把 A 原始方法或 C 系数扰动包装成“已实现”。
