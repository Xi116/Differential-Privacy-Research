# 实验 B 验证记录

验证日期：2026-10-17（Asia/Shanghai）

## 自动化测试

命令：`python tests/run_tests.py`

结果：**7/7 通过**，耗时 0.201 s。

- 解析梯度与中心差分一致；Taylor 最优解的无穷范数梯度残差 `<1e-12`。
- 完整参数为 `(b,w)`；改变 λ 不改变截距 Hessian 项，只改变 `w` 正则项。
- 拒绝没有 `public_domain_contract` 声明的边界文件，拒绝任何超出公开域的数据。
- 相同种子逐位复现；尺度严格等于 `Delta_1/epsilon`，ε 翻倍时尺度减半。
- 对 `n=2,d=1,x,y∈{0,1}` 的所有数据集与所有单记录替换做穷举，实际 L1 变化不超过理论上界。
- 数据拆分可复现、互斥、完备、固定大小，并且不读取标签做分层。
- 端到端结果格式与重复运行完全一致。

当前环境无法连接 Python 包索引，因此未能安装 `pytest`；这不影响上述内置测试运行。仓库仍保留
`tests/test_experiment_b.py`，在已安装 pytest 的环境中可额外运行。

## 编译与原代码完整性

`python -m compileall -q experiment_framework run_experiment_b.py tests`：通过。

与只读原始副本逐文件 SHA-256 对比，以下上游文件完全一致：

- `main_label.py`：`5C9DDA8F...B296995`
- `main_sample.py`：`66044C56...F6686`
- `utils.py`：`F8CE786D...C51448`
- `README.md`：`D5CE7226...AF2AEE`

## 真实数据冒烟实验

命令使用随项目的 `dataset/Synth.csv`，5 个 ε × 5 个种子，共 25 次。成功生成
`experiment_b_output/experiment_b_results.csv` 与 `run_config.json`。

- `n_train=800`，`n_test=200`，`d=20`，`lambda=1`。
- 所有非私有 Taylor 最优解的最优性残差均不超过 `2.78e-17`。
- 严格替换邻接全局 `Delta_1=85.6787613761945`。
- ε 为 0.5、1、2、4、8 时，拉普拉斯尺度分别为 171.3575、85.6788、42.8394、21.4197、10.7098。

精度接近随机水平，符合该保守全局界在 20 维下噪声极大的预期，不能用未经证明的较小尺度替代。
该冒烟实验对纯 DP 的解释仍以 `public_bounds/Synth.public.json` 中的 `[0,1]` 合成域确实由数据生成协议预先固定为前提；
原项目没有附生成器或独立数据字典，正式发布前需由数据所有者确认这一来源。
