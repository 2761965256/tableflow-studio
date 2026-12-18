# 表析 TableFlow · Streamlit 表格数据处理工作台

一个用 **Streamlit + pandas + Plotly** 构建的零代码表格数据处理 Web 应用：上传 CSV / Excel，完成数据体检、清洗、汇总统计、分组归类、可视化，并导出可直接交付的 CSV / Excel 工作簿。

[**在线体验（Streamlit Community Cloud）**](https://tableflow-studio.streamlit.app/) · [GitHub 仓库](https://github.com/2761965256/tableflow-studio) · [功能特性](#功能特性) · [本地运行](#本地运行) · [部署到 Streamlit Community Cloud](#部署到-streamlit-community-cloud)

> 在线地址：<https://tableflow-studio.streamlit.app/>。应用已部署成功，直接打开即可使用内置示例数据体验；首次打开或长时间未访问时，Streamlit Community Cloud 可能需要几十秒唤醒应用。

---

## 功能特性

| 工作区 | 能做什么 |
| --- | --- |
| **数据总览** | 行数、字段数、数值字段、缺失单元格、重复行 KPI；逐字段概览（类型、缺失率、唯一值、示例值）；体检结论；缺失值分布图；前 500 行数据预览 |
| **数据清洗** | 缺失值处理（删除行、均值填充、中位数填充、众数填充、常量填充）；重复值处理（按全部字段或指定字段，保留首次/末次）；文本清理（去首尾空白、合并连续空白、空串转缺失）；类型转换（小数 / 整数 / 文本 / 日期）；重命名与删除字段；四则运算计算列；最多 8 步撤销 + 一键恢复原始数据 |
| **统计汇总** | 对数值字段计算计数、缺失、唯一值、求和、均值、中位数、最小值、最大值、标准差、25% / 75% 分位数；Pearson 相关性热力图；统计表可单独下载 CSV |
| **分组统计** | 多字段分组 + 多数值字段 + 多指标聚合（记录数、求和、均值、中位数、最值、标准差、去重计数）；按指标排序、Top N 截取；分组对比条形图；**归类频次**模式统计每个类别的频次、占比与环形图 |
| **可视化** | 柱状图（聚合）、折线图（支持颜色分组与聚合）、散点图、直方图、箱线图、环形图；自动选择合理的默认字段 |
| **导出结果** | 清洗后数据 CSV（UTF-8 BOM）、当前数据 Excel、完整分析工作簿 Excel（原始数据 + 当前数据 + 字段概览 + 汇总统计 + 已生成的分组汇总 / 分类频次，自动设置表头样式、冻结首行、筛选与列宽） |

其他细节：

- **多格式读取**：CSV / TSV / TXT / XLSX（Excel 多工作表可在侧边栏切换）；自动识别 UTF-8 / GB18030 / Big5 / UTF-16 编码与 `, ; Tab |` 分隔符；自动跳过全空行列、补全无名列、消除重名列。
- **内置示例数据**：销售订单（64 行 × 14 列）与员工绩效（37 行 × 11 列），故意保留了少量缺失值、重复行与多余空格，打开即可体验完整流程。
- **真实工作流**：统计、分组、图表与导出都跟随当前工作数据；原始数据始终保留在会话中，可一键恢复。
- **界面体验**：柠檬黄主色 + 浅色通透布局 + 粉彩状态标签；懒加载标签页（只计算当前打开的页签）、响应式布局；所有图表统一配色和悬浮提示。
- **可测试**：核心逻辑全部为纯函数，配有 119 项 pytest 测试（含 Streamlit `AppTest` 界面冒烟测试），可在本地或 CI 中一键复跑。

### 界面设计

当前界面按「**Aurora 的浅色通透布局 + Airtable 的粉彩状态标签 + 柠檬黄主色**」实现，样式集中在 [`assets/styles.css`](assets/styles.css)：

- **布局**：取自 Aurora 的清爽仪表盘气质——白色内容卡片、细边框、轻阴影、充足留白、浅色侧边栏与紧凑的浅色顶部标题区，替代原来的深色大横幅。
- **主色**：柠檬黄 `#F5C84B`，用于主按钮、选中页签、分段控件、多选标签、上传区高亮和图表主色；黄色控件上统一使用深色文字，保证对比度。
- **状态标签**：取自 Airtable 的粉彩胶囊——薄荷绿表示健康 / 已包含，柠檬表示有缺失 / 需关注，粉红表示重复 / 高风险，天蓝表示信息，淡紫表示字段 / 分组。它们出现在体检结论、清洗状态条、侧边栏数据卡与导出清单中。
- **图表**：Plotly 主色改为柠檬黄，搭配雾蓝、薄荷、蜜桃、淡紫等辅助色；相关性热力图使用柔和的蓝—白—暖橙渐变。

## 界面预览

**线上版本（Streamlit Community Cloud）**

![线上版本](docs/screenshots/live_app.png)

以下截图均由真实浏览器在本地运行的应用中截取（1440 × 1150），完整截图集合见 [`docs/screenshots/`](docs/screenshots/)。

| 数据总览 | 数据清洗 |
| --- | --- |
| ![数据总览](docs/screenshots/overview.png) | ![数据清洗](docs/screenshots/cleaning.png) |
| **分组汇总** | **归类频次** |
| ![分组汇总](docs/screenshots/group.png) | ![归类频次](docs/screenshots/frequency.png) |
| **折线图（可视化）** | **导出结果** |
| ![折线图](docs/screenshots/line.png) | ![导出结果](docs/screenshots/export.png) |

更多截图：[欢迎页](docs/screenshots/welcome.png) · [统计汇总](docs/screenshots/summary.png) · [柱状图](docs/screenshots/visualization.png)

## 本地运行

环境要求：**Python 3.11 及以上**（推荐 3.12 / 3.13；本项目在 Python 3.14 + Streamlit 1.58.0 下完成验证）。

```powershell
# 1. 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装依赖
python -m pip install -r requirements.txt

# 3. 启动应用
python -m streamlit run app.py
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`；如果没有自动打开，手动访问该地址即可。

### 使用流程

1. 在左侧上传 CSV / TSV / TXT / XLSX 文件，或点击「销售订单示例 / 员工绩效示例」。
2. 在「数据总览」查看体检结论、字段概览与数据预览。
3. 在「数据清洗」按需处理缺失值、重复行、文本、类型、字段结构与计算列；每一步都可撤销。
4. 在「统计汇总」查看描述统计与相关性；在「分组统计」生成分组汇总或归类频次。
5. 在「可视化」选择图表类型与字段。
6. 在「导出结果」下载 CSV、单表 Excel 或完整分析工作簿。

## 内置示例数据

| 数据集 | 规模 | 字段亮点 | 刻意保留的数据问题 |
| --- | --- | --- | --- |
| 销售订单示例 | 64 行 × 14 列 | 订单日期、区域、城市、产品类别、销售渠道、数量、单价、折扣、销售额、利润、客户满意度、是否退货 | 11 个缺失单元格、2 行完全重复、3 处首尾多余空格 |
| 员工绩效示例 | 37 行 × 11 列 | 部门、职级、入职日期、工作城市、月度业绩、客户数、完成率、绩效评分、是否晋升 | 3 个缺失单元格、1 行完全重复、1 处多余空格 |

示例文件位于 `sample_data/`，由 `scripts/generate_sample_data.py` 以固定随机种子生成，可复现。

## 指标口径

- **计数**：字段的非空值个数；**记录数**：分组内的数据行数。
- **标准差**：样本标准差（`ddof=1`）；单条记录的标准差为空。
- **分位数**：线性插值（pandas 默认）。
- **去重计数**：该数值字段中非空且不重复的取值个数。
- **归类占比**：以当前工作数据的全部行数为分母；缺失值统一显示为「（空值）」。Top N 仅截取显示/导出行，不改变占比分母。
- **分组中的缺失键**：缺失值会作为独立分组保留，表格中显示为空单元格；绘图标签显示为「（空值）」。
- **求和 / 均值**：按字段分别计算，自动跳过缺失值；整组全部缺失时求和为 0、均值为空。
- **图表限制**：柱状图、分组对比图默认展示 Top N；散点图超过 3,000 个点时使用固定随机种子抽样绘制；折线图聚合点超过 3,000 个时仅展示排序后的最后 3,000 个点；环形图只展示 Top N 并把其余合并为「其他」。这些限制都不影响统计表与导出数据。

## 项目结构

```text
.
├── app.py                         # Streamlit 界面与交互
├── tableflow/
│   ├── file_io.py                 # 文件解析、校验、CSV / Excel 导出
│   ├── cleaning.py                # 清洗与计算列（纯函数，返回 CleanResult）
│   ├── analysis.py                # 汇总统计、分组汇总、归类频次、字段体检
│   ├── charts.py                  # Plotly 图表
│   └── samples.py                 # 内置示例数据读取
├── assets/styles.css              # 主题样式（柠檬黄主色 + 粉彩状态标签）
├── sample_data/                   # 示例 CSV
├── scripts/generate_sample_data.py
├── tests/                         # 单元测试与 AppTest 界面测试
├── docs/screenshots/              # 界面截图
├── .streamlit/config.toml         # 主题与上传大小配置
├── requirements.txt               # 运行依赖
├── requirements-dev.txt           # 运行 + 测试依赖
└── pytest.ini
```

## 运行测试

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

测试覆盖：

- `tests/test_file_io.py`：编码与分隔符探测、列名规范化、行数上限、多工作表 Excel、Excel 导出样式与边界情况。
- `tests/test_cleaning.py`：六类清洗操作与计算列的正常路径、边界条件、异常输入和不可变性。
- `tests/test_analysis.py`：字段分类、字段体检、统计指标口径、分组聚合、归类频次与占比、默认字段建议。
- `tests/test_charts.py`：六类图表与分组图、缺失图、相关性热力图的 trace 数据与布局。
- `tests/test_app.py`：欢迎页、载入示例、切换数据集、清洗 / 撤销 / 恢复、统计、分组、归类频次、六种图表、导出页的 Streamlit `AppTest` 冒烟测试。

> 说明：`tests/test_app.py` 通过会话状态键 `main_tabs` 切换标签页（新版 `st.tabs(on_change="rerun")` 的标签点击由前端维护，`AppTest` 无法直接模拟）。部署前的真实浏览器行为已单独验证。

## 部署到 Streamlit Community Cloud

应用不需要任何 API Key、数据库或 Secrets，依赖全部写在 `requirements.txt` 中，可直接部署到 [Streamlit Community Cloud](https://share.streamlit.io/)。

### 1. 把代码推送到 GitHub

本项目已创建公开的 GitHub 仓库：[**2761965256/tableflow-studio**](https://github.com/2761965256/tableflow-studio)，`main` 分支包含全部源码、示例数据、测试与部署配置。

如果你想部署到自己的 GitHub 账号，可以 fork 本仓库，或按下面的命令推送一份副本：

```powershell
# 在 GitHub 上新建一个空仓库（不要勾选 README / .gitignore / License），例如 tableflow-studio
git init
git add .
git commit -m "feat: TableFlow Streamlit table processing workbench"
git branch -M main
git remote add origin https://github.com/<your-github-name>/tableflow-studio.git
git push -u origin main
```

仓库需要是 **Public**，或确保你的 Streamlit Cloud 账号有权限读取私有仓库。

### 2. 在 Streamlit Community Cloud 创建应用

> 本项目已完成部署，线上地址：<https://tableflow-studio.streamlit.app/>。下面保留完整流程，方便你复现、迁移或部署自己的修改版本。

1. 打开 <https://share.streamlit.io/>，用 GitHub 账号登录并授权。
2. 点击 **Create app**（或 **New app**）→ 选择 **Deploy a public app from GitHub**。
3. 填写部署信息：
   - **Repository**：`2761965256/tableflow-studio`（或你自己的 fork）
   - **Branch**：`main`
   - **Main file path**：`app.py`
   - **App URL**（可选）：例如 `tableflow-studio`，最终地址为 `https://tableflow-studio.streamlit.app`
4. 展开 **Advanced settings**，选择 Python 版本；本项目实测可运行在 Python **3.14.11**（Streamlit Cloud 默认环境，安装了 pandas 3.1.2 / plotly 6.9.0）以及本地 Python 3.14 + pandas 3.0.3 / plotly 6.7.0。选择 3.12 / 3.13 也可，`requirements.txt` 中的版本范围覆盖 Python 3.11–3.14。
5. 点击 **Deploy!**，等待安装依赖并启动。首次部署通常需要 3–6 分钟，期间页面显示 “Your app is in the oven”。部署完成后，地址为 <https://tableflow-studio.streamlit.app/>。
6. 部署成功后，把地址分享给使用者即可；后续向 `main` 分支推送代码会自动触发重新部署。

> 启动命令由平台自动识别为 `streamlit run app.py`，无需额外配置 Procfile。应用的所有配置都在 `.streamlit/config.toml` 中，上传文件上限为 50 MB。

### 3. 部署后自检

- 首页能看到「表析 TableFlow」欢迎页与四步引导；
- 载入「销售订单示例」后，数据总览显示 64 行、14 列、11 个缺失单元格、2 行重复；
- 数据清洗 → 去重后行数变为 62；撤销后恢复为 64；
- 统计汇总默认生成 6 个数值字段的统计表；
- 分组统计能生成分组表与「归类频次」；
- 可视化六种图表均可切换；
- 导出页三个下载按钮可用，下载的 Excel 打开后包含相应工作表。

## 数据与隐私

- 应用本身只在 **当前 Streamlit 会话的内存** 中处理上传文件，不写入磁盘、不落数据库、不发送给第三方分析服务；刷新或关闭页面后会话数据与清洗步骤会被清空。
- 部署到 Streamlit Community Cloud 后，文件会通过网络传输到应用所在服务器并在内存中处理；请勿在公共演示实例上传敏感或机密数据。
- 导出文件由浏览器直接下载，不经过应用之外的存储。

## 已知限制

- 单个文件最多处理 **100,000 行**；Excel 工作簿导出上限为 **50,000 行**（更大的数据请使用 CSV 导出）。
- 数据与清洗步骤只存在于当前浏览器会话中，不支持多人协作、账号体系或持久化保存。
- 文本清理只作用于文本字段；日期 / 数值字段需要先转换类型再清理。
- 整数转换不会静默截断小数：包含 1.5 这类值的字段会提示先改为小数或使用计算列四舍五入。
- 大文件解析、绘图与 Excel 导出受部署环境内存和 CPU 限制，首次打开导出页时可能需要几秒准备文件。
- 图表为了可读性自动限制分类数或抽样点数（见「指标口径」），完整数据请以表格和导出文件为准。

## 技术栈

- [Streamlit](https://streamlit.io/) 1.58.0
- [pandas](https://pandas.pydata.org/) 2.2+ / 3.x
- [Plotly](https://plotly.com/python/) 6.x
- [openpyxl](https://openpyxl.readthedocs.io/) 3.1+
- [pytest](https://docs.pytest.org/) + Streamlit `AppTest`
