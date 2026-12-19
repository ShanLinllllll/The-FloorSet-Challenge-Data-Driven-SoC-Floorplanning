# 开发与实验文件约定

文中的命令和代码路径均以项目根目录为起点。

## 代码风格

Python 使用 Ruff 0.14.0：4 空格缩进、双引号、100 字符目标行宽、LF 换行；设置集中在 `pyproject.toml`。不格式化 `FloorSet/` 官方代码、`outputs/` 中的实验数据、下载包或虚拟环境。

PowerShell 使用 4 空格缩进，多行控制块，固定字符串使用单引号；目录切换放在 `try/finally` 中。`.editorconfig` 统一编辑器的缩进、换行与文件尾处理。

```powershell
# 安装固定版本的开发工具，运行时依赖仍使用 requirements-step1-lock.txt
.\.venv\Scripts\python.exe -I -m pip install -r requirements-dev.txt

# 格式化、检查
.\.venv\Scripts\python.exe -I -m ruff format .
.\run_checks.ps1
```

`run_checks.ps1` 检查 PowerShell 语法、Python 格式和静态规则，再运行单元测试。

准备好官方源码和公开验证集后，可运行以下命令，在同一时间预算下比较连接图启发式和 GNN 两种初始化方法。程序会在 `outputs/comparisons/` 下创建新的结果目录。

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 scripts/compare_gnn_pilot.py
```

[公开集逐例结果](reports/public-validation.csv) 包含合法化和最终布局的线长、面积、代价，以及实测时间和软约束违规数。各案例按模块数量加权，计算方式见[实验报告](reports/floorset-interim.pdf)。

按首页准备好官方源码和公开验证集后，运行 `.\run_checks.ps1 -Reports` 可在回归测试后复核报告。只检查已发布的结果可运行以下命令。

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 scripts/verify_results.py
```

脚本从[消融数据包](reports/floorset-ablations.zip)读取正式配置和早期两组 SA 对照的坐标，核对公开输入指纹、权重和评估器版本，用官方评估器逐例检查可行性及代价，并与公开 CSV、阶段表和 SA 记录交叉验证。计时取自原始实验。默认复核无需私有日志或训练集。

保有旧版配对归档的开发者可追加 `--legacy-dir <归档目录>` 复核历史结果。该选项另需归档中的 `final42/` 和 `development/`、本地训练清单及对应的原始训练数据。

训练、恢复和数据校验命令见[训练与复核](gnn-reproduction.md)。
