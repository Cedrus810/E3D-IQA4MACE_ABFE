# 试点 B2 续长到 2000 sweep：计划（2026-11-11，Claude 起草，等用户说“跑”）

依据：`RESULT.md` 中 B2 一节（500 sweep 时，起点间 a_0^K2 的 sd 为 3.18 kJ/mol，起点高低次序已被打乱，η=0 已和 MM 参考值一致）。
要回答的问题：起点间 sd 是否大致按 1/√N 下降（从 500 到 2000 sweep，预期约 3.2 → 1.6）。如果降不下来，说明高 η 需要新的局部移动，单靠加长没用。

## 计划表

| 项 | 内容 |
|---|---|
| 方法 | `k2_exchange.py --extend-from _pilotB2`：从 4 个已完成的 500 sweep 梯子精确续到 2000 sweep，新文件 tag `_pilotB2x2000`，原文件不动。η 网格、m=25、L、dt、Ω、head、后端都不变（合同不变） |
| 规模 | 4 个梯子，每个新增 1500 sweep：11 × 1500 = 16,500 次提议查询，加 11 次续接复查，即 16,511 次；合计 66,044 次。MM：每个梯子每 sweep 约 10 × 20 + 25 × 20 = 700 步，合计约 420 万步 |
| 命令（每个梯子） | `python k2_exchange.py acetamide --etas 0,0.1,…,1 --start-file ../2026-11-07_head_calibration/mm/prepP_S0.npz --start-label prepP --head <nvar-b> --backbone <POLAR-1-M> --init last --sweeps 2000 --checkpoint-every 50 --coords-every 10 --eta0-mm-updates 25 --tag _pilotB2x2000 --extend-from _pilotB2`，在 `experiments/2026-10-25_eta_hmc/` 下运行 |
| 多节点 | 可以：4 个梯子互相独立，每个一个进程，可以分到 1–4 个节点；一个梯子内部不能拆。每张 16 GB 卡最多 2 个梯子（单进程 5.2–5.9 GiB），24 GB 卡最多 3 个。每个进程的线程数 × 同节点进程数 ≤ 物理核数 |
| GPU 型号 | 4 个源梯子的检查点都写于 RTX 4080 SUPER（prep1、3 在 yayoi31，prep2、4 在 yayoi43）。放在 4080 SUPER 节点上是精确续接；放在其他型号上则改从缓存坐标续接，换新的积分器种子，记一条 continuation（统计上仍有效，但不是逐位重放）。两种都可以，由节点情况定 |
| 预计耗时 | 依据：B2 在 4080 SUPER 上实测每次查询 0.75–0.77 s（同卡 2–3 进程）。每个梯子 16,511 × 0.77 s ≈ 3.5 h。4 个梯子各占一个节点，或两节点各放 2 个，墙钟约 3.5 h；全放一张 16 GB 卡需分两轮，约 7 h。其他 GPU 型号没测过 |
| 能否续跑 | 能：同一命令重跑，从最后提交的 sweep 续接；换 GPU 型号时改从坐标续接，并记一条 continuation |
| 冒烟 | 续长路径：CPU 测试 1 项（`test_k2_exchange.TestK2Extend`，同型号逐位重放、换型号改从坐标续接），加 181 GPU 冒烟一次（3 标签，m=25，12 → 16 sweep，前 12 个 sweep 与源梯子逐位相同，`../2026-10-25_eta_hmc/logs/k2_ladder_m25_smoke/extend.log`） |
| 输出 | `experiments/2026-10-25_eta_hmc/runs/acetamide/k2ladder_S0_prep{1..4}_pilotB2x2000.npz`；报告 `report_pilotB2x2000.json`；日志 `logs/pilotB/B2x_prep*.log` |
| 不做 | 不改任何参数，不加起点，不自动再续 |

## 跑完后报告（只报实测值）

- 500、1000、1500、2000 sweep 时，起点间 a_0^K2 的 sd 和极差（每一档都用前 N 个 sweep，discard 20%），以及它和 1/√N 的对比。
- 每档的 η=0 ⟨δU⟩ 对 MM 参考值 −11.56；η=1 的有效样本数；ε_eta。
- 4 个起点合并的 a_0^K2、R_0、A_i^H，以及各起点之间 A_i^H 的差。

## 提交（2026-11-11，用户给了 yayoi29、yayoi30，均为 3090）

- `pbs_pilotB2x_yayoi29.zsh`（prep1、prep2）、`pbs_pilotB2x_yayoi30.zsh`（prep3、prep4），每台 2 个进程 × 8 线程。
- 源检查点写于 4080 SUPER，在 3090 上会改从缓存坐标续接，换新的积分器种子，记录里会有一条 continuation（after_sweep 500）。
- 耗时：3090 上 B1 同卡 2 进程时实测每次查询约 1.0 s，所以每个梯子约 16,511 × 1.0 s ≈ 4.6 h（比 4080 SUPER 上的 3.5 h 估计慢）。
