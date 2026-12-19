# FloorSet 官方数据与评估环境

安装命令见[项目首页](../README.md)。以下路径均相对于项目根目录。

## 目录

| 路径 | 内容 |
|---|---|
| `FloorSet/` | 官方源码快照与解压后的数据 |
| `FloorSet/floorset_lite/` | 修正后的训练集，按 worker 和布局文件保存 |
| `FloorSet/LiteTensorDataTest/` | 官方公开验证集，21–120 blocks |
| `.venv/` | 项目独立环境，Python 3.12、CUDA 版 PyTorch |
| `downloads/` | 原始下载包、版本和 SHA-256 校验记录 |
| `scripts/floorset_io.py` | 标签转换与求解器输入隔离 |

## 数据版本

官方源码提交：`aadddcc2238695eb21e6542b8a6cd9e9fe6b80fa`。源码通过官方 GitHub 归档获取，版本以 `downloads/source_manifest.json` 为准。

数据仓库版本：`7dc7c1bec07bcae583a274f5ed95e5be399cb8db`。

- 训练集使用官方当前加载器指定的 `LiteTensorData_v2.tar.gz`，而非旧的 `LiteTensorData.tar.gz`。解压目录是 `floorset_lite`。
- 公开验证集使用 `LiteTensorDataTest.tar.gz`。文件名里的 Test 不代表最终竞赛隐藏测试集。
- 压缩包均按照 Hugging Face 官方 LFS 元信息核对 SHA-256。具体大小、校验值和下载地址见 `downloads/*_manifest.json`。
- 样本总数以官方加载器的实测长度为准。完整包已经下载，不等于逐个检查了所有参考布局；训练数据抽查 10 个样本，验证数据检查全部 100 个样本。

## 字段和坐标

| 字段 | 含义 | 用途 |
|---|---|---|
| `area_targets` | 每个 block 的目标面积 | 模型和求解器输入 |
| `b2b_connectivity` | `(block_i, block_j, weight)` 边列表 | 输入 |
| `p2b_connectivity` | `(pin_i, block_j, weight)` 边列表 | 输入 |
| `pins_pos` | 固定 terminal 的 `(x,y)` | 输入 |
| `constraints` | `[fixed, preplaced, MIB_id, grouping_id, boundary]` | 输入 |
| `target_positions` | 仅填入允许读取的固定几何，其他字段为 `-1` | 输入 |
| `tree_sol`、`fp_sol`、`metrics` | 参考结构、参考布局、参考指标 | 标签或评估基准，不整体输入模型 |

训练集 `fp_sol` 字段顺序为 **`(w,h,x,y)`**；官方求解器要求 **`(x,y,w,h)`**，其中 `(x,y)` 是左下角坐标。验证集布局标签是多边形顶点，应先转换为矩形边界。适配层统一返回 `(x,y,w,h)`。

与官方评估接口一致：预放置块允许读取全部 `(x,y,w,h)`，仅固定形状的 block 允许读取 `(w,h)`，自由 block 的四个字段全部为 `-1`。适配层通过修改禁止读取的标签字段、比较前后求解器输入来检查泄漏。

两类加载器的 batch 结构不同：训练集返回 8 个张量；验证集返回 `(inputs, labels)`。不要直接复用同一段 batch 解包代码。

## 评估含义

无重叠、软块面积误差、固定尺寸和预放置几何属于硬约束。Grouping、MIB、boundary 属于软约束。复核布局时，评估器保留原始参考数据并逐项计算违规。

官方来源：[比赛说明](https://github.com/IntelLabs/FloorSet/tree/main/iccad2026contest)、[数据仓库](https://huggingface.co/datasets/IntelLabs/FloorSet/tree/main)。
