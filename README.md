# RHF-NN

球形无配对 RHF（PKA1 / PKO2）神经网络变分程序。当前主入口恢复自最初重构前的
波函数因子版本，并移植 RHFB 的能量训练目标、场变化学习率调度和 Σ± 停止判据。

网络每轮输出轨道因子，经正能投影和 QR 正交化后构造密度矩阵；训练中使用波函数
因子和自动微分。正能投影由前一轮求得的场构造，存在一轮滞后，因此另外记录当前
场的海泄漏与方程残差。保留原有七点前后向差分，不对角化 Dirac Hamiltonian，
不刷新子空间，也不嵌套传统轨道 SCF。Fortran 仅用于独立参考对比。

默认目标为 `2 E + 10 × 无海分支 barrier`（总能 E；`--energy-objective per_a`
恢复旧的 E/A 目标，梯度裁剪随 A 缩放以保持一致）。可行区内 barrier 为零，方程
残差只作诊断；逆 Hamiltonian 的 alignment 和 inverse-score 偏置关闭。默认按
总能选择最佳历史模型，收敛结果导出实际满足停止条件的最后状态。

## 运行与收敛

需要 Python >=3.10、PyTorch；在项目根目录执行 `python -m pip install -e .`。
物理计算使用 FP64，GPU 运行需匹配的 CUDA 环境。

```bash
python -m dpl_rhf train-rhf --model PKA1 --z 8 --n 8 \
  --converge-sigma-kev 10 --convergence-window 10 --convergence-patience 20 \
  --sigma-lr-patience 100 --min-lr 2e-5 --epochs 10000 \
  --device cuda --out outputs/PKA1/O16

# 同一目录续训，保留优化器和场变化窗口
python -m dpl_rhf train-rhf --model PKA1 --z 8 --n 8 \
  --resume --epochs 20000 --device cuda --out outputs/PKA1/O16
```

停止条件是中子、质子的四组局域场 `Σ₊ = V+S`、`Σ₋ = V−S` 在所有内部网格点上，
相对 10 轮前的最大绝对变化 **严格小于 10 keV，连续保持 20 轮**。场包含直接项
和 Fock 重排项；程序先乘 `ℏc` 将 fm⁻¹ 转为 MeV，再计算 keV 变化量。
这表示局域场的迭代稳定性，不代表与 Fortran 的绝对误差小于 10 keV，也不等于完整
非局域 RHF 方程残差达标。

`--epochs` 仅为安全上限；到达上限不会标记收敛。学习率采用 RHFB 的两阶段方案：

1. 第 0–599 轮（`--energy-phase-epochs 600`）：初始 `lr = 2e-3`，总能 50 轮内
   下降不足 1 keV（`--energy-plateau-kev`，绝对阈值）时减半；此阶段不按 Σ± 停止。
2. 第 600 轮起：学习率重置为 `2e-3`，Σ± 窗口变化在 100 轮内没有 10% 改善时
   减半；两阶段下限均为 `2e-5`。

`--resume --reset-lr` 可从指定 `--lr` 重新开始学习率调度。完整参数见 `python -m dpl_rhf train-rhf --help`。

`history.csv` 逐轮保存能量、Σ± 变化、连续达标轮数、学习率、海泄漏、方程残差
和耗时；`summary.json` 保存停止原因及收敛记录。场、密度、检查点另行保存。
计时比较须区分训练、初始化、导出与独立 Fortran 运行，不能把不同范围的时间混用。

## Fortran 对比

```bash
python -m dpl_rhf compare-core --kind rhf \
  --result outputs/PKA1/O16 --model PKA1 --z 8 --n 8 \
  --core-dir ../Core-1204 --out outputs/PKA1/O16/core
```

比较使用相同相互作用、核素与质心修正约定，同时记录能量、密度、场及半径差。
Σ± 的训练窗口变化和相对 Fortran 的场误差是两个独立指标。

### 精度（相对 Fortran Core-1204）

Σ± 阈值：O16/Ca 为 10 keV，Sn132/Pb208 为 20 keV；全部 10 个核均满足收敛条件。

| 核 | epoch | 训练墙时 (s) | ΔE/A (keV) | ΔE (keV) | Δr_ch (fm) | 占据能级 MAE (keV) | 非局域 R 相对误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PKA1 O16 | 600 | 162 | +0.625 | +9.99 | −8.8e-05 | 1.5 | 0.096% |
| PKA1 Ca40 | 938 | 448 | +0.207 | +8.29 | +3.9e-05 | 1.4 | 0.068% |
| PKA1 Ca48 | 932 | 471 | +0.241 | +11.56 | +1.9e-04 | 2.4 | 0.088% |
| PKA1 Sn132 | 1088 | 933 | +0.693 | +91.52 | +2.3e-04 | 9.3 | 0.270% |
| PKA1 Pb208 | 1073 | 1155 | +0.940 | +195.51 | +5.5e-04 | 14.9 | 0.445% |
| PKO2 O16 | 600 | 150 | +0.433 | +6.93 | +3.3e-05 | 0.6 | 0.098% |
| PKO2 Ca40 | 1021 | 431 | +0.155 | +6.21 | +9.7e-06 | 0.5 | 0.057% |
| PKO2 Ca48 | 976 | 452 | +0.207 | +9.94 | +8.0e-05 | 0.6 | 0.073% |
| PKO2 Sn132 | 967 | 771 | +1.336 | +176.37 | +1.0e-04 | 8.0 | 0.459% |
| PKO2 Pb208 | 902 | 867 | +2.549 | +530.12 | −4.3e-04 | 11.6 | 0.891% |

单卡 A100 40GB（与其他任务共享），训练墙时不含 Fortran。所有 ΔE > 0，与变分
上界一致。相比旧版（E/A 目标、`lr = 1e-3` 单阶段调度），ΔE/A 由 0.7–40 keV
降至 0.2–2.6 keV，能级 MAE 由 1.3–276 keV 降至 0.5–15 keV，训练墙时缩短
1.5–7 倍。

## 审稿诊断工具

```text
scripts/review_stationarity.py  # 末态 d_Σ、(I−P)hQ、(Π−P)h^∇Q 与直接轨道松弛
scripts/review_grid.py          # Δ_b 网格尺度（同一盒与边界，插值后正能投影）
scripts/review_levels.py        # 旋转不变选态 ‖Q†u_i‖² 与 Ca48 自旋–轨道劈裂
scripts/review_report.py        # 汇总为 Markdown 报告
```

`train-rhf --parametrization direct` 直接优化径向因子 Q（非神经对照，投影、
目标、调度和停止判据相同）；`--mesh-spacing`、`--box-radius` 设定网格。

## 项目结构

```text
dpl_rhf/models/density_matrix_net.py   # 轨道因子网络与正交化
dpl_rhf/models/direct_factors.py      # 直接径向因子对照
dpl_rhf/rhf/                          # RHF 泛函、算符、训练器
dpl_rhf/analysis/stationarity.py      # 驻定性诊断与直接轨道松弛
dpl_rhf/training/field_convergence.py # Σ± 窗口收敛跟踪
dpl_rhf/cli/                          # 训练、评估与参考对比
dpl_rhf/tests/                        # 数值与接口验证
scripts/                              # 安装及结果比较脚本
pyproject.toml                        # 打包与依赖
```

原密度矩阵重构版本及原始源码保存在 `backups/`，不同算法的 checkpoint 不混用。
`outputs/`、`backups/` 和本地参考资料不上传 GitHub。RMF 历史入口仍为 `train-rmf`。
独立的 [RHFB-NN](https://github.com/MoChen-5678/RHFB-NN) 及
`variants/blocked-rhfb/` 未参与本次修改。授权说明见 [LICENSES.md](LICENSES.md)。
