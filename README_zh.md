# E3D-IQA4MACE · ABFE

> 当前设计:[逐组 dummy、MM 采样、模型计算能量](DESIGN_2026-10-23_groupwise_dummy.md)。每个状态由**纯 MM MD** 采样——模型不提供 MD 力、不参与接拒;它只在报告端点给配体—环境耦合能量(按类平均,不逐帧)及其逐原子分解打分。
> 开工先读下文原理部分,再读 [HANDOFF_2026-10-28.md](HANDOFF_2026-10-28.md)。下文指向 RESEARCH_PLAN／STATUS／PROJECT_PLAN 的链接是旧记录,这些文件已移入 Archive。
> 2026-11-15 决策:端点修正 a_j 改用 §7.3.1 的 **MM 聚类+热力学**,§10 的 η-HMC 停用为历史。

[English](README.md) | **中文** | [日本語](README_ja.md)

**由物理规范固定的等变势给出原子分辨的结合自由能——一次计算,每个原子都有交代。**

多数等变 MLIP 把能量写成 `E = Σᵢ Eᵢ`,但由于消息传递把所有信息混进每个节点,
某个原子的 `Eᵢ` 并不能唯一地拆成分子内、静电与极化部分。把配体原子的 `Eᵢ`
乘以 λ,你并没有去掉它与环境的相互作用——你去掉的是一个任意的混合物:
一部分环境耦合、一部分配体自身内能,而且每个原子的混合比例都不一样。

本项目把"去掉"做成精确的:

```
E = Σᵢ E_intra(i) + Σ_{i<j} D_ij          (分解,锚定在可观测量上)
D_LE = Σ_{i∈L} Σ_{a∈E} D_ia                (配体—环境耦合)
```

分解**受物理可观测量约束**之后,原子自由能贡献就可以沿指定的炼金路径定义。
在精确系综、精确积分极限下其和等于总量;归因本身仍依赖路径约定。当前逐组
路线在 [设计 §7.5](DESIGN_2026-10-23_groupwise_dummy.md#75-原子分解误差与输出边界)
下输出"步 × 原子"矩阵,按移除步的总量与按原子归属的总量分开报告。
分子层面的原子归因尚未验证。

| | 逐原子 dG | QM 精度 | 极化 / 电荷转移 |
|---|---|---|---|
| MM-GBSA 逐残基 | 有(不可靠) | 无 | 无 |
| MM ABFE 逐组解耦 | 有 | 无 | 无 |
| 朴素 `Σᵢ Eᵢ` MLIP | 无 | 有 | 有 |
| **本工作** | **有** | **有** | **有** |

## 状态——进行中

### 现行路线(2026-11-15 决策):MM 聚类 + 热力学

配体按固定顺序**逐组**变 dummy;每个新状态由 MM MD 重新平衡与采样(水与环境
自然重排)。相邻端点用 MM 去电荷/软核 LJ 窗口桥接(BAR 得 ΔF^V)。模型只作为
端点修正进入:

- **端点修正 a_j(§7.3.1)**:端点 j 的 MM 生产帧聚类(MM 可算描述量上的 k-means);
  MLP 只给每类抽取的若干帧打分,`a_j^cl = −RT ln Σ_c p_c exp(−β⟨δU_j⟩_c)`,
  类布居 p_c 来自 MM 采样。MLP 不拟合、不筛帧——"你永远拟合不上 MLP"。
- **原子归因(§7.5)**:`A_(j,i)^cl` 与 `R_j^cl` 是**类层面的解析 η 积分**
  (`p_c(η) ∝ p_c·exp(−βη⟨δU_j⟩_c)`);严格闭合:`Σᵢ A_(j,i)^cl + R_j^cl = a_j^cl`。
  全程无 η 采样。
- **K2 目标身份(2026-11-07)**:冻结 backbone 的耦合决定总量(`δU = C_bb − C_MM`);
  学习 head 是原子读出,`q = C_bb − Σᵢ cH_i` 单列报告。四状态合同闭合到 6.0e−9 kJ/mol。

**首条溶剂腿结果(2026-11-15,acetamide):**
`ΔF_dec^K2 = ΣΔF^V − a_0^cl = +46.74 ± 0.59 kJ/mol`(k = 10 类;k = 2–20 扫描
给出 46.30–46.98;不确定度合并 MM 三重复 SD 0.49 与 prep 级重新聚类 bootstrap
0.34)。对应水合自由能 −46.7 kJ/mol;对照纯 MM −34.13,文献实验值约 −39.9 ~
−40.6(文献数字,未对原始条目核实)。逐帧加权(−30.08)与类平均(−11.56)按设计
并排报告,不当作误差隐藏。逐原子分解同批落地
(`experiments/2026-11-15_acetamide_solvent_cl/`)。溶剂腿通过验收后才推进复合物腿。

### η-HMC:已停用,作为诚实历史保留

此前的 η-HMC + K2 head 线(acetamide 试点 A/B1/B2,11 个 η × 4 起点,最长
2000 sweep)始终未收敛:a_0^K2 起点间极差 6.3–8.2 kJ/mol,η = 1 在 2000 sweep
时仍在漂移。漂移被诊断为真实物理——水在解耦配体周围重排,POLAR 的诱导极化
响应约是 MM 的 2.6 倍,MM 提议对模型偏移后的系综太慢。是这个诊断(而非模型
错误)催生了上面的聚类重设计。完整记录:`experiments/2026-11-08_k2_eta_acetamide/`,
决策见[设计 §7.3.1](DESIGN_2026-10-23_groupwise_dummy.md)。

### 已测量的地基(WP 时期记录)

- **负对照复现**(WP1):没有 IQA 监督时节点/边拆分不会自己收敛到 IQA——合成
  标签差 28×,冻结 `mace-omol-0` backbone 上差 49×;加监督后以几乎不变的 E/F
  精度完成重组。
- **`L_int` 钉住对和**(WP3):`Σ D_AB` 在 228 个留出 DES370K 体系上对
  CCSD(T)/CBS 相互作用能差 **0.27 kcal/mol**。
- **端点精确**(WP6):λ 必须掩*图*而不只是边能量;图掩码通过全部六项一致性测试。
- **顺序无关归因**(WP7):对角路径与穷举 Monte-Carlo Shapley 差总量 **0.82%**。
- **SAPT 分量监督**:对逐边 oracle 关掉 85% 的差距,真实 SAPT 数据 84–94%;
  工作点 `sapt+total`。
- **炼金 Hamiltonian 在 OpenMM 下运行**(WP8):经 `openmm.PythonForce`;端点
  身份过桥后差 1.2e-7 eV。
- **真实 MM 帧上的 head 校准**(11-07):10 个独立 2 ns prep 上 r = −16.44 ±
  0.11 kJ/mol;常数平移把留出 RMSE 从 17.70 降到 6.71 kJ/mol——水平误差与
  响应误差分开跟踪。

**未完成:**溶剂腿数字的验收(类数策略、独立复核运行)、复合物腿与完整结合
循环、真实 IQA 标签——迄今所有节点规范结果用的都是合成教师,它们证明的是
*一个*规范可以强加到冻结特征上,不证明 *IQA* 规范就在那里。

## 仓库布局

```
decomp/                 包本体
  head.py               backbone 无关的分解 head(节点 E_intra、边 D_ij)
  mace_adapter.py       把 head 挂到冻结 MACE backbone(WP4)
  lambda_mask.py        逐原子炼金耦合——"edge" / "graph" / "anchored"
  polar_es.py           MACE-POLAR-1 的显式配体—环境 Coulomb 通道
  losses.py             混合监督:E、F、IQA 规范、L_int、SAPT
  train.py              定义性实验的训练步
  data.py               DES370K 二聚体批次
  fe.py                 对角路径 TI、MBAR
  sampling.py           炼金 Hamiltonian 上的 Langevin 采样
  openmm_bridge.py      在 OpenMM 里跑学习的 Hamiltonian;切 ML 区
  hremd.py              λ 副本交换
  clusters.py           冻结 backbone 标记的溶剂簇

test_*.py               每文件一个实验(测量记录见 Archive/ RESEARCH_PLAN_v2 §13)
test_anchored.py        anchored Hamiltonian 的精确检查
run_polar.sh            MACE-POLAR-1 训练(每个 backbone 一个输出目录)
em_system.py            MM 最小化一条已准备的 ABFE 腿
prepare_data.py         一次性 DES370K → train/val/test 划分(按体系,不按行)
run_queue.sh            实验序列的集群队列
DESIGN_2026-10-23_groupwise_dummy.md   唯一现行设计稿
MODEL_DEFINITION_from_v3.md            backbone(MACE-POLAR-1-M,冻结)+ head + 训练配方
HANDOFF_2026-10-28.md                  当前状态入口(2026-11-11 更新)
experiments/            带日期的实验目录(脚本、日志、结果)
Archive/                已作废的 v1/v2/v3 计划、旧 STATUS、POLAR-shell——不要动
```

## 复现

环境:`e3nn`、`torch`、`mace-torch`、`pymbar`、`openmm`。
(开发环境:miniforge `openmm_dev`,e3nn 0.4.4——为 MACE-POLAR-1 降级——/
torch 2.12.0 / mace-torch 0.3.16)

```bash
# 1. 从 DESRES 下载 DES370K(https://www.deshawresearch.com/downloads/),
#    把 DES370K.csv 放在仓库根目录。
# 2. 构建按元素/电荷过滤的划分(hcno、organic、full):
python prepare_data.py

# 3. 跑实验序列(负对照、规范、端点、归因、联合臂 A–D):
./run_queue.sh            # 或逐个跑 test_*.py
```

每个 `test_*.py` 在 `logs/` 下写 JSON 记录、在 `ckpt/` 下写 head 检查点
(均 gitignore);上面引用的 WP 时期数字出自 Archive 中 RESEARCH_PLAN_v2 §13 的引注。

## 参考文献

- Shimamura & Nomura, *E3D-IQA* — arXiv:2609.00674(定义性实验:IQA 监督重组
  等变势的节点/边拆分)。
- DES370K:Merchant et al.,def2-TZVPD DFT 数据集,37 万条反势校正的
  CCSD(T)/CBS 二聚体相互作用能(D. E. Shaw Research)。
- MACE:Batatia et al.;`mace-omol-0` backbone 来自 OMol25 模型库。
