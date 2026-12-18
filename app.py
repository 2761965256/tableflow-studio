"""表析 TableFlow —— Streamlit 表格数据处理工作台。

启动：streamlit run app.py
"""

from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from tableflow import charts
from tableflow.analysis import (
    DEFAULT_GROUP_METRICS,
    DEFAULT_SUMMARY_METRICS,
    GROUP_METRICS,
    INTEGER_METRICS,
    SUMMARY_METRICS,
    category_counts,
    column_overview,
    correlation_matrix,
    group_summary,
    non_numeric_columns,
    numeric_columns,
    quality_notes,
    sort_group_result,
    suggested_group_sort_column,
    suggest_group_columns,
    suggest_measure_columns,
    summarize_numeric,
    text_columns,
)
from tableflow.cleaning import (
    OPERATORS,
    CleanResult,
    add_calculated_column,
    clean_text_columns,
    convert_column_types,
    drop_columns,
    drop_duplicates,
    drop_missing_rows,
    fill_missing,
    rename_column,
)
from tableflow.file_io import (
    EXCEL_ROW_LIMIT,
    MAX_ROWS,
    TableParseError,
    dataframe_to_csv_bytes,
    dataframes_to_excel_bytes,
    parse_table_bytes,
)
from tableflow.samples import SAMPLE_DATASETS, load_sample_data

# ---------------------------------------------------------------------------
# 页面配置与常量
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="表析 TableFlow · 表格数据处理工作台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

TAB_OVERVIEW = "数据总览"
TAB_CLEAN = "数据清洗"
TAB_SUMMARY = "统计汇总"
TAB_GROUP = "分组统计"
TAB_VISUAL = "可视化"
TAB_EXPORT = "导出结果"
TAB_LABELS = [TAB_OVERVIEW, TAB_CLEAN, TAB_SUMMARY, TAB_GROUP, TAB_VISUAL, TAB_EXPORT]

MAX_UNDO = 8
PREVIEW_ROWS = 500
PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}
MODE_GROUP = "分组汇总"
MODE_FREQ = "归类频次"
MODE_OPTIONS = [MODE_GROUP, MODE_FREQ]

TOP_N_GROUP = {"全部": None, "前 5": 5, "前 10": 10, "前 20": 20, "前 50": 50}
TOP_N_CHART = {"前 5": 5, "前 10": 10, "前 15": 15, "前 20": 20, "全部": None}
TOP_N_FREQ = {"全部": None, "前 5": 5, "前 10": 10, "前 15": 15, "前 20": 20}
TOP_N_PIE = {"前 5": 5, "前 8": 8, "前 10": 10, "前 12": 12, "全部": None}
CHART_TYPES = ["柱状图", "折线图", "散点图", "直方图", "箱线图", "环形图"]
AGG_OPTIONS = {"求和": "sum", "均值": "mean", "计数": "count"}
AGG_OPTIONS_FOR_LINE = {"求和": "sum", "均值": "mean", "计数": "count", "中位数": "median"}
FILL_LABELS = {
    "删除缺失行": "drop",
    "均值填充（数值字段）": "mean",
    "中位数填充（数值字段）": "median",
    "众数填充": "mode",
    "常量填充": "constant",
}
TYPE_LABELS_UI = {"小数": "float", "整数": "int", "文本": "text", "日期": "datetime"}
OPERATOR_LABELS_UI = {"加法 (+)": "add", "减法 (-)": "sub", "乘法 (×)": "mul", "除法 (÷)": "div"}

# ---------------------------------------------------------------------------
# 样式
# ---------------------------------------------------------------------------

APP_CSS = """
<style>
:root {
  --tf-ink: #0F172A;
  --tf-muted: #64748B;
  --tf-line: #E7EAF3;
  --tf-indigo: #4F46E5;
  --tf-bg: #F6F7FB;
}
.stApp {
  background:
    radial-gradient(1100px 500px at 6% -10%, #E0E7FF 0%, rgba(224, 231, 255, 0) 55%),
    radial-gradient(950px 460px at 98% 0%, #CFFAFE 0%, rgba(207, 250, 254, 0) 55%),
    var(--tf-bg);
  color: var(--tf-ink);
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1240px; padding-top: 1.35rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--tf-line); }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }

/* 主视觉 */
.tf-hero {
  position: relative;
  overflow: hidden;
  padding: 1.6rem 1.9rem 1.45rem;
  margin-bottom: 1.05rem;
  border-radius: 24px;
  background: linear-gradient(118deg, #111827 0%, #1E1B4B 42%, #312E81 72%, #0E7490 132%);
  color: #FFFFFF;
  box-shadow: 0 22px 46px -26px rgba(49, 46, 129, 0.78);
}
.tf-hero::after {
  content: "";
  position: absolute;
  right: -90px;
  top: -120px;
  width: 330px;
  height: 330px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(103, 232, 249, 0.35) 0%, rgba(103, 232, 249, 0) 68%);
  pointer-events: none;
}
.tf-kicker {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.13em;
  color: #C7D2FE;
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.16);
  padding: 0.28rem 0.65rem;
  border-radius: 999px;
  text-transform: uppercase;
}
.tf-hero h1 {
  margin: 0.65rem 0 0.35rem;
  font-size: clamp(1.85rem, 3vw, 2.55rem);
  font-weight: 800;
  letter-spacing: -0.02em;
  line-height: 1.12;
  color: #FFFFFF;
}
.tf-hero h1 span {
  background: linear-gradient(90deg, #A5B4FC, #67E8F9);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}
.tf-hero p {
  margin: 0;
  max-width: 760px;
  color: #DDE4FF;
  font-size: 0.97rem;
  line-height: 1.68;
}
.tf-hero-tags { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.95rem; }
.tf-hero-tag {
  font-size: 0.72rem;
  font-weight: 600;
  color: #E0E7FF;
  background: rgba(255, 255, 255, 0.09);
  border: 1px solid rgba(255, 255, 255, 0.12);
  padding: 0.24rem 0.58rem;
  border-radius: 999px;
}

/* 侧边栏 */
.tf-brand { display: flex; align-items: center; gap: 0.7rem; padding: 0.15rem 0 0.85rem; }
.tf-brand-logo {
  width: 2.35rem;
  height: 2.35rem;
  border-radius: 12px;
  background: linear-gradient(135deg, #4F46E5, #0EA5E9);
  display: grid;
  place-items: center;
  color: #FFFFFF;
  font-weight: 800;
  font-size: 1.02rem;
  box-shadow: 0 8px 18px -8px rgba(79, 70, 229, 0.75);
  flex: 0 0 auto;
}
.tf-brand-title { font-weight: 800; font-size: 1.03rem; color: #0F172A; line-height: 1.2; }
.tf-brand-sub { font-size: 0.7rem; color: #94A3B8; margin-top: 0.14rem; }
.tf-side-label {
  font-size: 0.7rem;
  font-weight: 800;
  letter-spacing: 0.09em;
  color: #94A3B8;
  text-transform: uppercase;
  margin: 0.45rem 0 0.35rem;
}
.tf-side-card {
  border: 1px solid var(--tf-line);
  background: linear-gradient(180deg, #F8FAFF, #FFFFFF);
  border-radius: 16px;
  padding: 0.85rem 0.9rem;
  margin: 0.35rem 0 0.55rem;
}
.tf-side-file {
  font-weight: 750;
  font-size: 0.88rem;
  color: #1E293B;
  overflow-wrap: anywhere;
  line-height: 1.45;
}
.tf-side-meta { color: #64748B; font-size: 0.74rem; margin-top: 0.25rem; line-height: 1.5; }
.tf-side-stats { display: flex; gap: 0.4rem; margin-top: 0.6rem; }
.tf-side-stat {
  flex: 1;
  background: #FFFFFF;
  border: 1px solid var(--tf-line);
  border-radius: 10px;
  padding: 0.4rem 0.35rem;
  text-align: center;
}
.tf-side-stat b { display: block; font-size: 0.98rem; color: #312E81; line-height: 1.3; }
.tf-side-stat span { font-size: 0.66rem; color: #94A3B8; }
.tf-side-foot {
  margin-top: 0.9rem;
  padding-top: 0.75rem;
  border-top: 1px dashed var(--tf-line);
  color: #94A3B8;
  font-size: 0.7rem;
  line-height: 1.65;
}

/* 指标卡 */
[data-testid="stMetric"] {
  background: #FFFFFF;
  border: 1px solid var(--tf-line);
  border-radius: 16px;
  padding: 13px 16px 11px;
  box-shadow: 0 14px 28px -26px rgba(15, 23, 42, 0.5);
}
[data-testid="stMetricLabel"] p { color: #64748B !important; font-size: 0.79rem !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #0F172A; font-weight: 800; }

/* 标签页 */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.32rem;
  background: rgba(255, 255, 255, 0.82);
  border: 1px solid var(--tf-line);
  border-radius: 15px;
  padding: 0.34rem;
  box-shadow: 0 14px 30px -28px rgba(15, 23, 42, 0.4);
}
.stTabs [data-baseweb="tab"] {
  height: 2.4rem;
  padding: 0 1rem;
  border-radius: 10px;
  color: #64748B;
  font-weight: 650;
  font-size: 0.9rem;
}
.stTabs [aria-selected="true"] { background: #EEF2FF !important; color: #4338CA !important; }
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 0.35rem; }

/* 标题 */
.tf-section-title {
  font-size: 1.14rem;
  font-weight: 800;
  letter-spacing: -0.01em;
  color: #0F172A;
  margin: 0.95rem 0 0.18rem;
}
.tf-section-sub { font-size: 0.83rem; color: #64748B; margin: 0 0 0.75rem; line-height: 1.6; }
.tf-sub-title { font-size: 0.94rem; font-weight: 750; color: #1E293B; margin: 0.2rem 0 0.55rem; }

/* 欢迎页步骤卡 */
.tf-steps { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.8rem; margin: 0.55rem 0 1.15rem; }
.tf-step {
  background: rgba(255, 255, 255, 0.88);
  border: 1px solid var(--tf-line);
  border-radius: 18px;
  padding: 1rem 1rem 0.95rem;
  box-shadow: 0 18px 34px -30px rgba(15, 23, 42, 0.45);
}
.tf-step-no {
  display: inline-grid;
  place-items: center;
  width: 2rem;
  height: 2rem;
  border-radius: 10px;
  background: #EEF2FF;
  color: #4338CA;
  font-weight: 800;
  font-size: 0.76rem;
  margin-bottom: 0.55rem;
}
.tf-step h4 { margin: 0 0 0.28rem; font-size: 0.95rem; color: #0F172A; }
.tf-step p { margin: 0; font-size: 0.8rem; color: #64748B; line-height: 1.62; }
.tf-welcome-panel {
  background: rgba(255, 255, 255, 0.9);
  border: 1px solid var(--tf-line);
  border-radius: 20px;
  padding: 1.05rem 1.2rem 1.1rem;
  margin-top: 0.25rem;
  box-shadow: 0 20px 40px -34px rgba(15, 23, 42, 0.5);
}
.tf-welcome-panel h4 { margin: 0 0 0.2rem; font-size: 1rem; color: #0F172A; }
.tf-welcome-panel p { margin: 0 0 0.65rem; font-size: 0.82rem; color: #64748B; }
.tf-capability-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.4rem; }
.tf-capability {
  font-size: 0.75rem;
  color: #475569;
  background: #FFFFFF;
  border: 1px solid var(--tf-line);
  border-radius: 999px;
  padding: 0.3rem 0.65rem;
}
@media (max-width: 900px) {
  .tf-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tf-hero { padding: 1.3rem 1.2rem 1.2rem; border-radius: 20px; }
  .block-container { padding-top: 1rem; }
}
@media (max-width: 560px) {
  .tf-steps { grid-template-columns: 1fr; }
}

/* 按钮与输入 */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(135deg, #4F46E5, #4338CA) !important;
  border: 1px solid #4338CA !important;
  color: #FFFFFF !important;
  box-shadow: 0 10px 20px -14px rgba(79, 70, 229, 0.9);
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover { filter: brightness(1.06); border-color: #3730A3 !important; }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { border-radius: 10px; font-weight: 600; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
div[data-testid="stExpander"] details {
  border-radius: 14px;
  border-color: var(--tf-line);
  background: rgba(255, 255, 255, 0.74);
}
.tf-tip {
  border-left: 3px solid #818CF8;
  background: #F5F7FF;
  border-radius: 0 10px 10px 0;
  padding: 0.6rem 0.8rem;
  color: #475569;
  font-size: 0.81rem;
  line-height: 1.65;
  margin-top: 0.6rem;
}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 会话状态与缓存
# ---------------------------------------------------------------------------


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "raw": None,
        "working": None,
        "raw_label": "",
        "source_kind": None,
        "filename": "",
        "upload_name": None,
        "sheets": {},
        "sheet_names": [],
        "active_sheet": None,
        "upload_id": None,
        "upload_error": None,
        "version": 0,
        "undo": [],
        "flash": None,
        "summary_result": None,
        "group_result": None,
        "freq_result": None,
        "group_last_columns": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_data(show_spinner=False, max_entries=8)
def _parse_uploaded(data: bytes, filename: str) -> dict[str, pd.DataFrame]:
    return parse_table_bytes(data, filename)


@st.cache_data(show_spinner=False, max_entries=4)
def _load_sample_cached(sample_key: str) -> pd.DataFrame:
    return load_sample_data(sample_key)


@st.cache_data(show_spinner="正在准备导出文件…", max_entries=6)
def _csv_export(df: pd.DataFrame) -> bytes:
    return dataframe_to_csv_bytes(df)


@st.cache_data(show_spinner="正在准备导出文件…", max_entries=4)
def _excel_export(sheets: dict[str, pd.DataFrame]) -> bytes:
    return dataframes_to_excel_bytes(sheets)


def _clear_results() -> None:
    st.session_state.summary_result = None
    st.session_state.group_result = None
    st.session_state.freq_result = None
    st.session_state.group_last_columns = []


def _set_dataset(
    df: pd.DataFrame,
    *,
    raw_label: str,
    source_kind: str,
    filename: str,
    sheets: dict[str, pd.DataFrame] | None = None,
    active_sheet: str | None = None,
) -> None:
    raw = df.copy(deep=True)
    st.session_state.raw = raw
    st.session_state.working = raw.copy(deep=True)
    st.session_state.raw_label = raw_label
    st.session_state.source_kind = source_kind
    st.session_state.filename = filename
    st.session_state.sheets = sheets or {}
    st.session_state.sheet_names = list((sheets or {}).keys())
    st.session_state.active_sheet = active_sheet
    st.session_state.undo = []
    st.session_state.version = int(st.session_state.get("version", 0)) + 1
    _clear_results()
    st.session_state["main_tabs"] = TAB_OVERVIEW


def _clear_dataset() -> None:
    st.session_state.raw = None
    st.session_state.working = None
    st.session_state.raw_label = ""
    st.session_state.source_kind = None
    st.session_state.filename = ""
    st.session_state.undo = []
    st.session_state.version = int(st.session_state.get("version", 0)) + 1
    _clear_results()


def _load_sample_cb(sample_key: str) -> None:
    meta = SAMPLE_DATASETS[sample_key]
    try:
        df = _load_sample_cached(sample_key)
    except Exception as exc:  # 打包资源缺失等异常要在界面上给出提示
        st.session_state.flash = ("error", f"示例数据加载失败：{exc}")
        return
    _set_dataset(
        df,
        raw_label=meta["title"],
        source_kind="sample",
        filename=meta["filename"],
    )
    st.session_state.flash = ("success", f"已载入「{meta['title']}」：{len(df):,} 行 × {df.shape[1]} 列。")


def _use_upload_cb() -> None:
    sheets: dict[str, pd.DataFrame] = st.session_state.get("sheets") or {}
    upload_name = st.session_state.get("upload_name")
    if not sheets or not upload_name:
        return
    active = st.session_state.get("active_sheet")
    sheet = active if active in sheets else next(iter(sheets))
    st.session_state.sheet_choice = sheet
    _set_dataset(
        sheets[sheet],
        raw_label=f"{upload_name} · {sheet}" if len(sheets) > 1 else upload_name,
        source_kind="upload",
        filename=upload_name,
        sheets=sheets,
        active_sheet=sheet,
    )
    st.session_state.flash = ("info", f"已切换回上传文件「{upload_name}」（工作表：{sheet}）。")


def _switch_sheet_cb() -> None:
    sheet = st.session_state.get("sheet_choice")
    sheets: dict[str, pd.DataFrame] = st.session_state.get("sheets") or {}
    upload_name = st.session_state.get("upload_name")
    if not sheet or sheet not in sheets or not upload_name:
        return
    _set_dataset(
        sheets[sheet],
        raw_label=f"{upload_name} · {sheet}" if len(sheets) > 1 else upload_name,
        source_kind="upload",
        filename=upload_name,
        sheets=sheets,
        active_sheet=sheet,
    )
    st.session_state.flash = ("info", f"已切换到工作表「{sheet}」。")


def _reset_cb() -> None:
    raw = st.session_state.get("raw")
    if raw is None:
        return
    st.session_state.working = raw.copy(deep=True)
    st.session_state.undo = []
    st.session_state.version = int(st.session_state.get("version", 0)) + 1
    _clear_results()
    st.session_state.flash = ("info", "已恢复到原始数据，所有清洗步骤已清空。")


def _undo_cb() -> None:
    undo = st.session_state.get("undo") or []
    if not undo:
        return
    previous = undo.pop()
    st.session_state.undo = undo
    st.session_state.working = previous
    st.session_state.version = int(st.session_state.get("version", 0)) + 1
    _clear_results()
    st.session_state.flash = ("info", "已撤销上一步清洗操作。")


def _handle_upload(uploaded: Any) -> None:
    """处理新上传的文件；文件未变化时直接返回。"""
    data = uploaded.getvalue()
    fingerprint = hashlib.sha1(data).hexdigest() + f":{uploaded.name}"
    if fingerprint == st.session_state.get("upload_id"):
        return
    st.session_state.upload_id = fingerprint
    st.session_state.flash = None
    try:
        sheets = _parse_uploaded(data, uploaded.name)
    except TableParseError as exc:
        st.session_state.upload_error = str(exc)
        st.session_state.flash = ("error", f"文件解析失败：{exc}")
        return
    except Exception as exc:  # 防止坏文件直接让整个应用崩溃
        st.session_state.upload_error = f"读取文件时发生意外错误：{exc}"
        st.session_state.flash = ("error", st.session_state.upload_error)
        return

    first_sheet = next(iter(sheets))
    st.session_state.upload_error = None
    st.session_state.upload_name = uploaded.name
    st.session_state.sheet_choice = first_sheet
    label = f"{uploaded.name} · {first_sheet}" if len(sheets) > 1 else uploaded.name
    _set_dataset(
        sheets[first_sheet],
        raw_label=label,
        source_kind="upload",
        filename=uploaded.name,
        sheets=sheets,
        active_sheet=first_sheet,
    )
    st.session_state.flash = (
        "success",
        f"已读取「{uploaded.name}」：{len(sheets[first_sheet]):,} 行 × {sheets[first_sheet].shape[1]} 列。",
    )
    st.rerun()


def _commit_outcome(outcome: CleanResult) -> None:
    """把一次清洗结果提交到工作数据；未变化时只提示。"""
    if not outcome.changed:
        st.info(outcome.message)
        return
    undo = st.session_state.undo
    undo.append(st.session_state.working)
    if len(undo) > MAX_UNDO:
        undo.pop(0)
    st.session_state.undo = undo
    st.session_state.working = outcome.df.reset_index(drop=True)
    st.session_state.version = int(st.session_state.get("version", 0)) + 1
    _clear_results()
    st.session_state.flash = ("success", outcome.message)
    st.rerun()


def _run_clean(operation: Callable[[], CleanResult]) -> None:
    try:
        outcome = operation()
    except ValueError as exc:
        st.error(str(exc))
        return
    _commit_outcome(outcome)


# ---------------------------------------------------------------------------
# 小型界面辅助
# ---------------------------------------------------------------------------


def _show_flash() -> None:
    flash = st.session_state.get("flash")
    if not flash:
        return
    st.session_state.flash = None
    level, message = flash
    show = getattr(st, level, st.info)
    show(message)


def _section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="tf-section-title">{html.escape(title)}</div>'
        f'<div class="tf-section-sub">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def _sub_title(title: str) -> None:
    st.markdown(f'<div class="tf-sub-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def _ensure_choice(key: str, default: Any, options: list[Any]) -> Any:
    """在创建 selectbox 前保证会话状态中的选项仍然有效。"""
    if st.session_state.get(key) not in options:
        st.session_state[key] = default
    return st.session_state[key]


def _plotly(fig: Any) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)


def _suggest_x_column(df: pd.DataFrame) -> str:
    """为折线图优先挑选日期 / 时间列。"""
    columns = [str(column) for column in df.columns]
    datetime_cols = [c for c in columns if pd.api.types.is_datetime64_any_dtype(df[c].dtype)]
    if datetime_cols:
        return datetime_cols[0]
    tokens = ("日期", "时间", "月份", "月度", "年度", "date", "time", "month", "year")
    for column in columns:
        if any(token in column.lower() for token in tokens):
            return column
    return columns[0]


def _default_agg_for(column: str) -> str:
    lowered = (column or "").lower()
    tokens = ("率", "评分", "得分", "满意度", "单价", "价格", "均值", "平均", "ratio", "rate", "score", "price")
    return "mean" if any(token in lowered for token in tokens) else "sum"


def _summary_column_config(metrics: list[str]) -> dict[str, Any]:
    config: dict[str, Any] = {"字段": st.column_config.TextColumn("字段", width="medium")}
    for metric in metrics:
        if metric in INTEGER_METRICS:
            config[metric] = st.column_config.NumberColumn(metric, format="%d")
        else:
            config[metric] = st.column_config.NumberColumn(metric, format="%.2f")
    return config


def _metric_column_config(df: pd.DataFrame, group_cols: list[str]) -> dict[str, Any]:
    config: dict[str, Any] = {}
    for column in df.columns:
        if column in group_cols:
            continue
        if column == "记录数":
            config[column] = st.column_config.NumberColumn(column, format="%d")
        else:
            config[column] = st.column_config.NumberColumn(column, format="%.2f")
    return config


def _safe_stem(filename: str) -> str:
    stem = Path(filename or "").stem or "tableflow"
    return re.sub(r'[\\/:*?"<>|]+', "_", stem).strip() or "tableflow"


def _render_hero() -> None:
    st.markdown(
        """
        <div class="tf-hero">
          <div class="tf-kicker">Streamlit · Pandas · Plotly</div>
          <h1>表析 <span>TableFlow</span></h1>
          <p>上传表格，几步完成数据体检、清洗、汇总统计、分组归类与可视化，最后导出可直接交付的 CSV 或 Excel 工作簿。</p>
          <div class="tf-hero-tags">
            <span class="tf-hero-tag">零代码</span>
            <span class="tf-hero-tag">CSV / TSV / XLSX</span>
            <span class="tf-hero-tag">实时预览</span>
            <span class="tf-hero-tag">可撤销清洗</span>
            <span class="tf-hero-tag">多表导出</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_welcome() -> None:
    _section_header("从表格到结论，只需要四步", "不需要写代码，也不用安装 Excel 插件；在浏览器里完成一次完整的数据处理流程。")
    st.markdown(
        """
        <div class="tf-steps">
          <div class="tf-step">
            <div class="tf-step-no">01</div>
            <h4>导入数据</h4>
            <p>在左侧上传 CSV、TSV、TXT 或 XLSX 文件，也可以直接载入内置销售 / 员工绩效示例。</p>
          </div>
          <div class="tf-step">
            <div class="tf-step-no">02</div>
            <h4>体检与清洗</h4>
            <p>查看缺失、重复与字段类型；按需填充缺失值、去重、清理文本、转换类型、创建计算列。</p>
          </div>
          <div class="tf-step">
            <div class="tf-step-no">03</div>
            <h4>统计与分析</h4>
            <p>一键计算汇总、均值、最值、标准差；按分类字段分组聚合，或统计归类频次与占比。</p>
          </div>
          <div class="tf-step">
            <div class="tf-step-no">04</div>
            <h4>可视化与导出</h4>
            <p>用柱状图、折线图、散点图、直方图、箱线图和环形图观察规律，导出 CSV 或 Excel 工作簿。</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            """
            <div class="tf-welcome-panel" style="border:0; padding:0; margin:0; box-shadow:none; background:transparent;">
              <h4>先载入一份示例数据试试</h4>
              <p>示例数据特意保留了少量缺失值、重复行与多余空格，方便你完整体验「数据体检 → 清洗 → 统计 → 导出」。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col1, col2, col3 = st.columns([1, 1, 1.25], vertical_alignment="center")
        with col1:
            st.button(
                "销售订单示例",
                key="welcome_sales_btn",
                icon=SAMPLE_DATASETS["sales"]["icon"],
                type="primary",
                width="stretch",
                on_click=_load_sample_cb,
                args=("sales",),
            )
        with col2:
            st.button(
                "员工绩效示例",
                key="welcome_hr_btn",
                icon=SAMPLE_DATASETS["hr"]["icon"],
                width="stretch",
                on_click=_load_sample_cb,
                args=("hr",),
            )
        with col3:
            st.caption("也可以直接把文件拖到左侧上传区域；支持一次上传多个工作表。")
        st.markdown(
            """
            <div class="tf-capability-row">
              <span class="tf-capability">描述统计</span>
              <span class="tf-capability">分组求和 / 均值 / 最值</span>
              <span class="tf-capability">归类频次与占比</span>
              <span class="tf-capability">缺失值处理</span>
              <span class="tf-capability">重复值处理</span>
              <span class="tf-capability">类型转换</span>
              <span class="tf-capability">计算列</span>
              <span class="tf-capability">6 种图表</span>
              <span class="tf-capability">Excel 多表导出</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="tf-tip">
          <b>数据安全提示：</b>所有文件只在当前 Streamlit 会话的内存中处理，不会写入磁盘，也不会发送给第三方。
          刷新页面或关闭标签页后，当前会话的数据与清洗步骤会被清空；请及时导出结果。
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------


def _render_sidebar() -> None:
    st.markdown(
        """
        <div class="tf-brand">
          <div class="tf-brand-logo">表</div>
          <div>
            <div class="tf-brand-title">表析 TableFlow</div>
            <div class="tf-brand-sub">表格数据处理工作台</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="tf-side-label">1 · 导入数据</div>', unsafe_allow_html=True)
    st.caption("支持 CSV / TSV / TXT / XLSX（多工作表可选）；单文件最大 50MB、最多 100,000 行。")

    uploaded = st.file_uploader(
        "上传 CSV / Excel 文件",
        type=["csv", "tsv", "txt", "xlsx"],
        help="支持 CSV、TSV、TXT 与 XLSX（多工作表可选）；单文件最大 50MB、最多处理 100,000 行。",
        key="uploader",
    )
    if uploaded is not None:
        _handle_upload(uploaded)
        if st.session_state.get("upload_error"):
            st.error(st.session_state.upload_error)
    elif st.session_state.get("upload_id") is not None:
        # 用户从上传组件中移除了文件：清理上传状态；若正在查看上传文件则清空工作区。
        st.session_state.upload_id = None
        st.session_state.upload_error = None
        st.session_state.sheets = {}
        st.session_state.sheet_names = []
        st.session_state.active_sheet = None
        st.session_state.upload_name = None
        if st.session_state.get("source_kind") == "upload":
            _clear_dataset()
            st.session_state.flash = ("info", "已移除上传文件，工作区已清空。")
            st.rerun()

    if (
        st.session_state.get("source_kind") == "upload"
        and not st.session_state.get("upload_error")
        and len(st.session_state.get("sheet_names") or []) > 1
    ):
        st.selectbox(
            "选择工作表",
            options=list(st.session_state.sheet_names),
            key="sheet_choice",
            on_change=_switch_sheet_cb,
        )

    st.markdown('<div class="tf-side-label">或者 · 载入示例数据</div>', unsafe_allow_html=True)
    for sample_key, meta in SAMPLE_DATASETS.items():
        st.button(
            meta["button"],
            key=f"sample_{sample_key}_sidebar",
            icon=meta["icon"],
            width="stretch",
            on_click=_load_sample_cb,
            args=(sample_key,),
            help=meta["description"],
        )

    if (
        st.session_state.get("working") is not None
        and st.session_state.get("source_kind") == "sample"
        and uploaded is not None
        and st.session_state.get("sheets")
    ):
        st.button(
            "切换回上传文件",
            key="use_upload_btn",
            icon=":material/upload_file:",
            width="stretch",
            on_click=_use_upload_cb,
        )

    working: pd.DataFrame | None = st.session_state.get("working")
    if working is not None:
        missing_cells = int(working.isna().sum().sum())
        source_label = "示例数据" if st.session_state.get("source_kind") == "sample" else "上传文件"
        applied_steps = len(st.session_state.get("undo") or [])
        status = f"已应用 {applied_steps} 步清洗" if applied_steps else "尚未清洗"
        st.markdown(
            f"""
            <div class="tf-side-card">
              <div class="tf-side-file">{html.escape(str(st.session_state.get('raw_label') or '当前数据'))}</div>
              <div class="tf-side-meta">{source_label} · {status}</div>
              <div class="tf-side-stats">
                <div class="tf-side-stat"><b>{len(working):,}</b><span>行</span></div>
                <div class="tf-side-stat"><b>{working.shape[1]}</b><span>字段</span></div>
                <div class="tf-side-stat"><b>{missing_cells:,}</b><span>缺失</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("使用小贴士", expanded=False):
        st.markdown(
            "- **先体检再清洗**：在「数据总览」查看缺失、重复与字段类型。\n"
            "- **每一步都可撤销**：清洗操作最多保留 8 步撤销记录；恢复原始数据会清空撤销栈。\n"
            "- **统计跟随工作数据**：统计、分组和图表都基于清洗后的当前数据，导出也包含原始数据。\n"
            "- **Excel 导出上限**：工作簿最多导出 50,000 行；更大的数据请使用 CSV。"
        )

    st.markdown(
        '<div class="tf-side-foot">数据仅在当前会话内存中处理，不写入磁盘、不发送给第三方。<br>刷新或关闭页面后会话会被清空。</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tab 1：数据总览
# ---------------------------------------------------------------------------


def render_overview(df: pd.DataFrame) -> None:
    _section_header("数据总览", "先看整体健康度，再决定要做什么清洗。字段概览、缺失分布和原始预览都在这里。")
    overview = column_overview(df)
    total_rows = len(df)
    total_cells = max(1, total_rows * df.shape[1])
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    numeric_count = len(numeric_columns(df))

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("数据行数", f"{total_rows:,}", border=True, help="当前工作数据的总行数（含重复行）。")
    col2.metric("字段数", f"{df.shape[1]}", border=True, help="当前工作数据的总列数。")
    col3.metric("数值字段", f"{numeric_count}", border=True, help="可参与求和、均值、最值等计算的字段数量。")
    col4.metric("缺失单元格", f"{missing_cells:,}", border=True, help="当前工作数据中所有空值单元格的数量。")
    col5.metric("重复行", f"{duplicate_rows:,}", border=True, help="所有字段完全相同的重复数据行。")
    st.caption(
        f"缺失单元格占全部单元格的 {missing_cells / total_cells * 100:.2f}%；"
        f"重复行占全部行的 {(duplicate_rows / total_rows * 100) if total_rows else 0:.2f}%。"
    )

    with st.container(border=True):
        _sub_title("体检结论")
        for level, message in quality_notes(df, overview):
            if level == "success":
                st.success(message, icon=":material/check_circle:")
            else:
                st.warning(message, icon=":material/warning:")

    _section_header("字段概览", "每个字段的类型、完整度、唯一值数量和示例值一目了然。")
    st.dataframe(
        overview,
        width="stretch",
        hide_index=True,
        height=min(480, 44 + 35 * len(overview)),
        column_config={
            "字段": st.column_config.TextColumn("字段", width="medium"),
            "类型": st.column_config.TextColumn("类型", width="small"),
            "非空数": st.column_config.NumberColumn("非空数", format="%d"),
            "缺失数": st.column_config.NumberColumn("缺失数", format="%d"),
            "缺失率(%)": st.column_config.NumberColumn("缺失率 (%)", format="%.2f"),
            "唯一值数": st.column_config.NumberColumn("唯一值数", format="%d"),
            "示例值": st.column_config.TextColumn("示例值", width="large"),
        },
    )

    if missing_cells > 0:
        with st.container(border=True):
            _sub_title("缺失值分布")
            _plotly(charts.missing_figure(overview))
            st.caption("仅列出存在缺失的字段；长列表可滚动查看，悬停可查看缺失数与缺失率。")

    _section_header("数据预览", "预览前 500 行，排序、搜索和全屏查看都不会改变数据本身。")
    preview = df.head(PREVIEW_ROWS)
    st.dataframe(preview, width="stretch", hide_index=True, height=400)
    if total_rows > PREVIEW_ROWS:
        st.caption(f"仅预览前 {PREVIEW_ROWS:,} 行，共 {total_rows:,} 行；统计、图表与导出始终基于完整数据。")
    else:
        st.caption(f"共 {total_rows:,} 行 × {df.shape[1]} 列。可点击表格右上角的全屏按钮查看完整数据。")


# ---------------------------------------------------------------------------
# Tab 2：数据清洗
# ---------------------------------------------------------------------------


def render_cleaning(df: pd.DataFrame, version: int) -> None:
    _section_header(
        "数据清洗",
        "每一步都只作用在当前工作数据上，并自动加入撤销栈；原始数据会一直保留，直到你切换或移除数据源。",
    )
    undo_count = len(st.session_state.get("undo") or [])
    info_col1, info_col2, info_col3 = st.columns([1.15, 1.15, 2.1], vertical_alignment="center")
    with info_col1:
        st.metric("当前工作数据", f"{len(df):,} 行", border=True, help="清洗后的数据会同步用于统计、分组、图表与导出。")
    with info_col2:
        st.metric("可撤销步骤", f"{undo_count} / {MAX_UNDO}", border=True, help="最多保留最近 8 步清洗操作。")
    with info_col3:
        btn_col1, btn_col2, _ = st.columns([1, 1, 1.1])
        with btn_col1:
            st.button(
                "撤销上一步",
                key="clean_undo_btn",
                icon=":material/undo:",
                width="stretch",
                disabled=undo_count == 0,
                on_click=_undo_cb,
            )
        with btn_col2:
            st.button(
                "恢复原始数据",
                key="clean_reset_btn",
                icon=":material/restart_alt:",
                width="stretch",
                disabled=(undo_count == 0 and st.session_state.get("working") is not None and st.session_state.get("raw") is not None and st.session_state.working.equals(st.session_state.raw)),
                on_click=_reset_cb,
            )

    if len(df) == 0:
        st.warning("当前工作数据没有数据行。可以点击上方「撤销上一步」或「恢复原始数据」继续。")

    total_missing = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    missing_field_count = int((df.isna().sum() > 0).sum())
    text_fields = text_columns(df)
    numeric_fields = numeric_columns(df)
    columns_all = [str(column) for column in df.columns]

    # 1. 缺失值处理 ---------------------------------------------------------
    with st.expander(
        f"缺失值处理 · 当前 {total_missing:,} 个缺失单元格 / {missing_field_count} 个字段",
        expanded=total_missing > 0,
    ):
        missing_fields = [str(c) for c in df.columns if df[c].isna().any()]
        with st.form("form_missing", border=False):
            cols = st.multiselect(
                "选择要处理的字段",
                options=columns_all,
                default=missing_fields or columns_all,
                key=f"miss_cols_{version}",
                placeholder="选择包含缺失值的字段",
            )
            strategy_label = st.radio(
                "处理方式",
                options=list(FILL_LABELS),
                horizontal=True,
                key=f"miss_strategy_{version}",
            )
            constant_value = st.text_input(
                "常量填充值（仅“常量填充”时使用）",
                placeholder="例如：0、未知、待补充",
                key=f"miss_const_{version}",
            )
            st.caption("均值 / 中位数只作用于所选字段中的数值列；众数与常量可用于文本列。无法解析的数字不会写入数值列。")
            submitted = st.form_submit_button("应用缺失值处理", type="primary", icon=":material/cleaning_services:", width="content")
            if submitted:
                strategy = FILL_LABELS[strategy_label]
                if strategy == "drop":
                    _run_clean(lambda: drop_missing_rows(df, cols))
                else:
                    _run_clean(lambda: fill_missing(df, cols, strategy, constant_value if strategy == "constant" else None))

    # 2. 重复值处理 ---------------------------------------------------------
    with st.expander(f"重复值处理 · 当前 {duplicate_count:,} 行完全重复", expanded=False):
        with st.form("form_duplicates", border=False):
            subset = st.multiselect(
                "判定重复的字段（留空 = 按全部字段判断）",
                options=columns_all,
                default=[],
                key=f"dedupe_cols_{version}",
                placeholder="留空表示所有字段都相同才算重复",
            )
            keep_label = st.radio(
                "保留哪一条",
                options=["保留首次出现的记录", "保留末次出现的记录"],
                horizontal=True,
                key=f"dedupe_keep_{version}",
            )
            st.caption("只勾选部分字段时，这些字段取值都相同的行会被视为重复；更适合按业务主键去重。")
            submitted = st.form_submit_button("删除重复行", type="primary", icon=":material/filter_alt:", width="content")
            if submitted:
                _run_clean(lambda: drop_duplicates(df, subset, "first" if keep_label.startswith("保留首次") else "last"))

    # 3. 文本清理 -----------------------------------------------------------
    with st.expander(f"文本清理 · {len(text_fields)} 个文本字段可清理", expanded=False):
        if not text_fields:
            st.info("当前没有可清理的文本字段；数值、日期与布尔字段不参与文本清理。")
        else:
            with st.form("form_text", border=False):
                text_selected = st.multiselect(
                    "选择文本字段",
                    options=text_fields,
                    default=text_fields,
                    key=f"text_cols_{version}",
                )
                st.caption("会去除首尾空白、合并连续空白，并把空字符串转为缺失值；不会修改数字或日期字段。")
                submitted = st.form_submit_button("清理文本字段", type="primary", icon=":material/format_clear:", width="content")
                if submitted:
                    _run_clean(lambda: clean_text_columns(df, text_selected))

    # 4. 类型转换 -----------------------------------------------------------
    with st.expander("类型转换 · 文本 / 数值 / 日期互转", expanded=False):
        with st.form("form_convert", border=False):
            convert_cols = st.multiselect(
                "选择要转换的字段",
                options=columns_all,
                default=[],
                key=f"convert_cols_{version}",
                placeholder="可同时选择多个字段",
            )
            target_label = st.radio(
                "目标类型",
                options=list(TYPE_LABELS_UI),
                horizontal=True,
                key=f"convert_target_{version}",
            )
            st.caption("转换为数值或日期时，无法解析的非空值会被置为缺失；包含小数的字段不能无损转换为整数。")
            submitted = st.form_submit_button("转换字段类型", type="primary", icon=":material/sync_alt:", width="content")
            if submitted:
                _run_clean(lambda: convert_column_types(df, convert_cols, TYPE_LABELS_UI[target_label]))

    # 5. 重命名与删除列 ------------------------------------------------------
    with st.expander("字段管理 · 重命名 / 删除字段", expanded=False):
        rename_tab, drop_tab = st.tabs(["重命名字段", "删除字段"])
        with rename_tab:
            with st.form("form_rename", border=False):
                old_name = st.selectbox(
                    "选择要重命名的字段",
                    options=columns_all,
                    key=f"rename_old_{version}",
                )
                new_name = st.text_input(
                    "新字段名",
                    placeholder="例如：销售金额（万元）",
                    key=f"rename_new_{version}",
                )
                submitted = st.form_submit_button("重命名字段", type="primary", icon=":material/edit:", width="content")
                if submitted:
                    _run_clean(lambda: rename_column(df, old_name, new_name))
        with drop_tab:
            with st.form("form_drop", border=False):
                drop_selected = st.multiselect(
                    "选择要删除的字段",
                    options=columns_all,
                    default=[],
                    key=f"drop_cols_{version}",
                    placeholder="至少需要保留一列",
                )
                if len(drop_selected) >= len(columns_all) and columns_all:
                    st.caption("不能删除全部字段，请至少保留一列。")
                st.caption("删除字段会立即反映到后续的统计、分组、图表与导出中。")
                submitted = st.form_submit_button("删除所选字段", type="primary", icon=":material/delete:", width="content")
                if submitted:
                    _run_clean(lambda: drop_columns(df, drop_selected))

    # 6. 计算列 -------------------------------------------------------------
    with st.expander("计算列 · 用四则运算生成新字段", expanded=False):
        if not numeric_fields:
            st.info("当前没有数值字段，无法创建计算列。可以先在「类型转换」中把文本字段转换为小数。")
        elif len(df) == 0:
            st.info("当前工作数据为空，暂时无法计算新列。")
        else:
            with st.form("form_calc", border=False):
                calc_col1, calc_col2, calc_col3 = st.columns([1.15, 1.25, 1.0])
                with calc_col1:
                    new_col_name = st.text_input(
                        "新字段名",
                        value="新计算列",
                        key=f"calc_name_{version}",
                    )
                with calc_col2:
                    left_col = st.selectbox(
                        "左操作数（数值字段）",
                        options=numeric_fields,
                        key=f"calc_left_{version}",
                    )
                with calc_col3:
                    op_label = st.selectbox(
                        "运算符",
                        options=list(OPERATOR_LABELS_UI),
                        key=f"calc_op_{version}",
                    )
                operand_col1, operand_col2, operand_col3 = st.columns([1.0, 1.15, 1.0])
                with operand_col1:
                    right_mode = st.radio(
                        "右操作数类型",
                        options=["字段", "常数"],
                        horizontal=True,
                        key=f"calc_right_mode_{version}",
                    )
                with operand_col2:
                    right_col = st.selectbox(
                        "右操作数字段",
                        options=numeric_fields,
                        index=min(1, len(numeric_fields) - 1),
                        key=f"calc_right_col_{version}",
                    )
                with operand_col3:
                    right_value = st.number_input(
                        "右操作数常数",
                        value=1.0,
                        step=1.0,
                        key=f"calc_right_val_{version}",
                    )
                decimals = st.slider(
                    "结果保留小数位",
                    min_value=0,
                    max_value=6,
                    value=2,
                    key=f"calc_decimals_{version}",
                )
                st.caption("除法遇到 0 时，该行结果会置为缺失；常数模式会忽略右侧字段选择。")
                submitted = st.form_submit_button("创建计算列", type="primary", icon=":material/calculate:", width="content")
                if submitted:
                    _run_clean(
                        lambda: add_calculated_column(
                            df,
                            new_col_name,
                            left_col,
                            OPERATOR_LABELS_UI[op_label],
                            right_col=right_col if right_mode == "字段" else None,
                            right_value=None if right_mode == "字段" else float(right_value),
                            decimals=int(decimals),
                        )
                    )


# ---------------------------------------------------------------------------
# Tab 3：统计汇总
# ---------------------------------------------------------------------------


def render_summary(df: pd.DataFrame, version: int) -> None:
    _section_header("统计汇总", "对数值字段一键计算计数、缺失、求和、均值、中位数、最值、标准差与分位数。")
    numeric_fields = numeric_columns(df)
    if not numeric_fields:
        st.session_state.summary_result = None
        st.info("当前数据没有数值字段。可以到「数据清洗 → 类型转换」把文本字段转换为小数后再来统计。")
        return

    col1, col2 = st.columns([1.15, 1.25])
    with col1:
        selected_cols = st.multiselect(
            "统计字段（数值列）",
            options=numeric_fields,
            default=numeric_fields,
            key=f"sum_cols_{version}",
            placeholder="选择要统计的数值字段",
        )
    with col2:
        selected_metrics = st.multiselect(
            "统计指标",
            options=list(SUMMARY_METRICS),
            default=[metric for metric in DEFAULT_SUMMARY_METRICS if metric in SUMMARY_METRICS],
            key=f"sum_metrics_{version}",
            placeholder="选择统计指标",
        )

    if not selected_cols or not selected_metrics:
        st.session_state.summary_result = None
        st.warning("请至少选择一个统计字段和一个统计指标。")
        return

    summary = summarize_numeric(df, selected_cols, selected_metrics)
    st.session_state.summary_result = summary

    _sub_title("描述统计表")
    st.dataframe(
        summary,
        width="stretch",
        hide_index=True,
        height=min(620, 44 + 36 * len(summary)),
        column_config=_summary_column_config(selected_metrics),
    )
    caption_col, download_col = st.columns([4, 1], vertical_alignment="center")
    with caption_col:
        st.caption("计数 = 非空值个数；标准差为样本标准差（ddof=1）；25% / 75% 分位采用线性插值。")
    with download_col:
        st.download_button(
            "下载统计表 CSV",
            data=_csv_export(summary),
            file_name="汇总统计.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
            key="dl_summary_csv",
        )

    with st.expander("相关性分析 · Pearson 相关系数热力图", expanded=False):
        corr = correlation_matrix(df, selected_cols)
        if corr.shape[0] < 2 or corr.isna().all().all():
            st.info("至少选择两个具有有效数值的字段，才能查看相关性。")
        else:
            with st.container(border=True):
                _plotly(charts.correlation_heatmap(corr))
            st.caption("r 越接近 1 表示正相关越强，越接近 -1 表示负相关越强；相关不代表因果。")


# ---------------------------------------------------------------------------
# Tab 4：分组统计
# ---------------------------------------------------------------------------


def render_group(df: pd.DataFrame, version: int) -> None:
    _section_header("分组统计", "按分类字段分组计算求和、均值、最值等指标；或统计单个字段的归类频次与占比。")
    if len(df) == 0:
        st.session_state.group_result = None
        st.session_state.freq_result = None
        st.warning("当前数据为空，无法进行分组统计。")
        return

    mode = st.segmented_control(
        "分析方式",
        options=MODE_OPTIONS,
        default=MODE_GROUP,
        key=f"group_mode_{version}",
        required=True,
        label_visibility="collapsed",
    )
    if mode == MODE_FREQ:
        _render_frequency(df, version)
        return
    if mode != MODE_GROUP:
        st.session_state.group_result = None
        return
    _render_group_summary(df, version)


def _render_group_summary(df: pd.DataFrame, version: int) -> None:
    numeric_fields = numeric_columns(df)
    group_default = suggest_group_columns(df, limit=1)
    measure_default = suggest_measure_columns(df, limit=2)
    columns_all = [str(column) for column in df.columns]

    col1, col2 = st.columns([1.2, 1.15])
    with col1:
        group_cols = st.multiselect(
            "分组字段（可多选）",
            options=columns_all,
            default=group_default,
            key=f"group_cols_{version}",
            placeholder="例如：区域、产品类别",
        )
        st.caption("通常选择区域、类别等分类字段；选择多个字段时会按组合逐层拆分。")
    with col2:
        value_cols = st.multiselect(
            "数值字段（可多选）",
            options=numeric_fields,
            default=measure_default,
            key=f"group_values_{version}",
            placeholder="可留空，此时只统计记录数",
        )
    metrics = st.multiselect(
        "统计指标",
        options=list(GROUP_METRICS),
        default=DEFAULT_GROUP_METRICS,
        key=f"group_metrics_{version}",
        placeholder="选择聚合方式",
    )

    if not group_cols:
        st.session_state.group_result = None
        st.info("请至少选择一个分组字段。")
        return
    if not metrics:
        st.session_state.group_result = None
        st.warning("请至少选择一个统计指标。")
        return

    if not value_cols:
        effective_metrics = ["记录数"]
        if metrics != ["记录数"]:
            st.caption("未选择数值字段时，仅计算「记录数」指标。")
    else:
        effective_metrics = metrics

    try:
        result = group_summary(df, group_cols, value_cols, effective_metrics)
    except ValueError as exc:
        st.session_state.group_result = None
        st.error(str(exc))
        return

    group_cols = [str(column) for column in group_cols]
    metric_cols = [str(column) for column in result.columns if str(column) not in group_cols]
    if not metric_cols or result.empty:
        st.session_state.group_result = result
        st.info("没有可展示的分组结果。")
        return

    sort_key = f"group_sort_{version}"
    order_key = f"group_order_{version}"
    top_key = f"group_top_{version}"
    _ensure_choice(sort_key, suggested_group_sort_column(result, group_cols), metric_cols)
    _ensure_choice(order_key, "降序", ["降序", "升序"])
    _ensure_choice(top_key, "全部", list(TOP_N_GROUP))

    sort_col1, sort_col2, sort_col3 = st.columns([1.4, 1.0, 1.0])
    with sort_col1:
        sort_by = st.selectbox("排序指标", options=metric_cols, key=sort_key)
    with sort_col2:
        order = st.selectbox("排序方向", options=["降序", "升序"], key=order_key)
    with sort_col3:
        top_label = st.selectbox("显示范围", options=list(TOP_N_GROUP), key=top_key)

    display = sort_group_result(
        result,
        sort_by,
        ascending=(order == "升序"),
        top_n=TOP_N_GROUP[top_label],
    )
    st.session_state.group_result = display

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("分组数量", f"{len(result):,}", border=True, help="当前字段组合下的不同分组总数。")
    kpi2.metric("当前显示", f"{len(display):,}", border=True, help="按排序与显示范围截取后的分组行数。")
    kpi3.metric("覆盖数据行", f"{len(df):,}", border=True, help="每个数据行都属于某个分组，因此覆盖全部工作数据。")

    chart_metric = "记录数" if "记录数" in result.columns else metric_cols[0]
    with st.container(border=True):
        _sub_title(f"分组对比 · 按「{chart_metric}」展示 Top {min(12, len(display))}")
        _plotly(charts.group_bar_figure(display, group_cols, chart_metric, top_n=12))
        hints = [f"图表按「{chart_metric}」降序展示当前结果中的前 12 个分组"]
        if sort_by != chart_metric:
            hints.append(f"表格按「{sort_by}」{order}排列")
        st.caption("；".join(hints) + "。悬停可查看完整分组标签与数值。")

    _sub_title("分组明细")
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        height=min(620, 44 + 36 * len(display)),
        column_config=_metric_column_config(display, group_cols),
    )
    st.caption("记录数 = 分组内的数据行数；去重计数 = 该数值字段非空且不重复的取值个数；标准差为样本标准差（ddof=1）。")


def _render_frequency(df: pd.DataFrame, version: int) -> None:
    category_candidates = non_numeric_columns(df) or [str(column) for column in df.columns]
    columns_order = {str(column): index for index, column in enumerate(df.columns)}
    category_candidates = sorted(
        category_candidates,
        key=lambda column: (df[column].nunique(dropna=True), columns_order.get(column, 0)),
    )
    suggested = suggest_group_columns(df, limit=1)
    default_field = suggested[0] if suggested and suggested[0] in category_candidates else category_candidates[0]

    col1, col2 = st.columns([1.6, 1.0])
    with col1:
        field = st.selectbox(
            "归类字段",
            options=category_candidates,
            index=category_candidates.index(default_field),
            key=f"freq_col_{version}",
            help="统计该字段每个取值的记录数与占比。",
        )
    with col2:
        top_label = st.selectbox(
            "显示范围",
            options=list(TOP_N_FREQ),
            index=list(TOP_N_FREQ).index("前 10"),
            key=f"freq_top_{version}",
        )
    st.caption("按字段取值归类，统计每个类别的记录数与占比；缺失值统一归为“（空值）”。占比以当前全部数据行为分母。")

    full_counts = category_counts(df, field, top_n=None)
    top_n = TOP_N_FREQ[top_label]
    display = full_counts.head(top_n).reset_index(drop=True) if top_n else full_counts.copy()
    st.session_state.freq_result = display

    if full_counts.empty:
        st.info("当前字段没有可统计的分类值。")
        return

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("类别数量", f"{len(full_counts):,}", border=True, help="包含缺失值归类的不同取值个数。")
    kpi2.metric("当前显示", f"{len(display):,}", border=True, help="按显示范围截取后的类别行数。")
    kpi3.metric("第一类占比", f"{full_counts['占比(%)'].iloc[0]:.1f}%", border=True, help=f"占比最高的类别：{full_counts['分类值'].iloc[0]}")
    st.caption(f"占比最高：{full_counts['分类值'].iloc[0]}（{int(full_counts['频次'].iloc[0]):,} 条）。")

    chart_col, table_col = st.columns([1.05, 1.0], gap="medium")
    with chart_col:
        with st.container(border=True):
            _sub_title("归类占比")
            _plotly(charts.pie_figure(full_counts, top_n=8))
            if len(full_counts) > 8:
                st.caption(f"环形图展示频次最高的 8 个类别，其余 {len(full_counts) - 8} 个类别合并为“其他”；右侧表格为当前显示范围。")
            else:
                st.caption("环形图展示全部类别；悬停可查看频次与精确占比。")
    with table_col:
        _sub_title("频次明细")
        st.dataframe(
            display,
            width="stretch",
            hide_index=True,
            height=min(440, 44 + 35 * len(display)),
            column_config={
                "分类值": st.column_config.TextColumn("分类值", width="medium"),
                "频次": st.column_config.NumberColumn("频次", format="%d"),
                "占比(%)": st.column_config.NumberColumn("占比 (%)", format="%.2f"),
            },
        )
        st.caption("显示范围仅影响表格与导出的行数；占比始终以全部记录数为分母。")


# ---------------------------------------------------------------------------
# Tab 5：可视化
# ---------------------------------------------------------------------------


def render_visualization(df: pd.DataFrame, version: int) -> None:
    _section_header("数据可视化", "选择图表类型与字段，快速观察分布、趋势与异常。所有图表都基于当前工作数据。")
    if len(df) == 0:
        st.warning("当前数据为空，暂时无法绘图。请先恢复或载入数据。")
        return

    numeric_fields = numeric_columns(df)
    all_columns = [str(column) for column in df.columns]
    category_fields = non_numeric_columns(df)
    chart_type = st.segmented_control(
        "图表类型",
        options=CHART_TYPES,
        default=CHART_TYPES[0],
        key=f"chart_type_{version}",
        required=True,
        label_visibility="collapsed",
    )
    st.caption("提示：数据量较大时，图表会自动限制显示的分类数量或抽样点数；统计与导出不受影响。")

    if chart_type == "柱状图":
        with st.container(border=True):
            col1, col2, col3, col4 = st.columns([1.35, 1.35, 1.0, 1.0])
            with col1:
                default_x = (suggest_group_columns(df, limit=1) or all_columns[:1])[0]
                x_key = f"bar_x_{version}"
                _ensure_choice(x_key, default_x if default_x in all_columns else all_columns[0], all_columns)
                x = st.selectbox("分类字段（X 轴）", options=all_columns, key=x_key)
            with col2:
                y_options = ["按记录数统计"] + numeric_fields
                measures = suggest_measure_columns(df, limit=1)
                preferred_y = measures[0] if measures and measures[0] in numeric_fields else (numeric_fields[0] if numeric_fields else "按记录数统计")
                y_key = f"bar_y_{version}"
                _ensure_choice(y_key, preferred_y if preferred_y in y_options else "按记录数统计", y_options)
                y_choice = st.selectbox("数值字段（Y 轴）", options=y_options, key=y_key)
            with col3:
                agg_label = st.selectbox(
                    "聚合方式",
                    options=list(AGG_OPTIONS),
                    index=0,
                    key=f"bar_agg_{version}",
                    disabled=(y_choice == "按记录数统计"),
                )
            with col4:
                top_label = st.selectbox("显示范围", options=list(TOP_N_CHART), index=1, key=f"bar_top_{version}")
            y_field = None if y_choice == "按记录数统计" else y_choice
            fig = charts.bar_figure(df, x, y_field, agg=AGG_OPTIONS[agg_label], top_n=TOP_N_CHART[top_label])
            _plotly(fig)
            if y_field is None:
                st.caption("当前按记录数统计：每个分类的柱高等于记录条数，并按记录数降序显示前 N 个分类。")
            else:
                st.caption(f"当前对「{y_field}」做{agg_label}聚合，并按聚合结果降序显示前 N 个分类；同一分类的多条记录会先合并计算。")

    elif chart_type == "折线图":
        if not numeric_fields:
            st.info("折线图至少需要一个数值字段。可以到「数据清洗 → 类型转换」把文本列转换为小数。")
            return
        with st.container(border=True):
            col1, col2, col3, col4 = st.columns([1.25, 1.2, 1.0, 1.15])
            with col1:
                default_x = _suggest_x_column(df)
                x_key = f"line_x_{version}"
                _ensure_choice(x_key, default_x if default_x in all_columns else all_columns[0], all_columns)
                x = st.selectbox("横轴（X 轴）", options=all_columns, key=x_key, help="默认优先选择日期 / 时间字段。")
            with col2:
                measures = suggest_measure_columns(df, limit=1)
                default_y = measures[0] if measures and measures[0] in numeric_fields else numeric_fields[0]
                y_key = f"line_y_{version}"
                _ensure_choice(y_key, default_y, numeric_fields)
                y = st.selectbox("纵轴（Y 轴）", options=numeric_fields, key=y_key)
            with col3:
                default_agg = _default_agg_for(y)
                agg_labels_for_line = list(AGG_OPTIONS_FOR_LINE)
                default_agg_label = next((label for label, code in AGG_OPTIONS_FOR_LINE.items() if code == default_agg), "求和")
                agg_key = f"line_agg_{version}"
                _ensure_choice(agg_key, default_agg_label, agg_labels_for_line)
                agg_label = st.selectbox("聚合方式", options=agg_labels_for_line, key=agg_key)
            with col4:
                color_options = ["不分组"] + [
                    column
                    for column in category_fields
                    if column != x and 1 <= df[column].nunique(dropna=True) <= 12
                ]
                color_key = f"line_color_{version}"
                _ensure_choice(color_key, "不分组", color_options)
                color_choice = st.selectbox("颜色分组", options=color_options, key=color_key)
            color = None if color_choice == "不分组" else color_choice
            fig = charts.line_figure(df, x, y, color=color, agg=AGG_OPTIONS_FOR_LINE[agg_label])
            _plotly(fig)
            note = (
                f"对相同「{x}」" + (f"与「{color}」" if color else "") + f"的多条记录先做{agg_label}聚合，再按横轴排序连线。"
            )
            if len(df) > charts.MAX_LINE_POINTS:
                note += f" 当聚合后的点数超过 {charts.MAX_LINE_POINTS:,} 个时，仅展示排序后的最后 {charts.MAX_LINE_POINTS:,} 个点。"
            st.caption(note)

    elif chart_type == "散点图":
        if len(numeric_fields) < 2:
            st.info("散点图至少需要两个数值字段。可以到「数据清洗 → 类型转换」补充数值列。")
            return
        with st.container(border=True):
            col1, col2, col3 = st.columns([1.2, 1.2, 1.2])
            measures = suggest_measure_columns(df, limit=2)
            default_x = measures[0] if measures and measures[0] in numeric_fields else numeric_fields[0]
            default_y = measures[1] if len(measures) > 1 and measures[1] in numeric_fields else (numeric_fields[1] if numeric_fields[1] != default_x else numeric_fields[0])
            with col1:
                x_key = f"scatter_x_{version}"
                _ensure_choice(x_key, default_x, numeric_fields)
                x = st.selectbox("横轴（数值）", options=numeric_fields, key=x_key)
            with col2:
                y_key = f"scatter_y_{version}"
                _ensure_choice(y_key, default_y, numeric_fields)
                y = st.selectbox("纵轴（数值）", options=numeric_fields, key=y_key)
            with col3:
                color_options = ["不分组"] + [column for column in all_columns if column not in (x, y)]
                color_key = f"scatter_color_{version}"
                _ensure_choice(color_key, "不分组", color_options)
                color_choice = st.selectbox("颜色分组（可选）", options=color_options, key=color_key)
            color = None if color_choice == "不分组" else color_choice
            fig = charts.scatter_figure(df, x, y, color=color)
            _plotly(fig)
            valid_points = int(df[[x, y]].dropna().shape[0])
            note = "每个点代表一条记录" + (f"，颜色区分「{color}」的取值" if color else "") + "。"
            if valid_points > charts.MAX_SCATTER_POINTS:
                note += f" 有效数据点 {valid_points:,} 个，超过 {charts.MAX_SCATTER_POINTS:,} 个，图中使用固定随机种子抽样绘制；统计结果不受影响。"
            st.caption(note)

    elif chart_type == "直方图":
        if not numeric_fields:
            st.info("直方图至少需要一个数值字段。可以到「数据清洗 → 类型转换」把文本列转换为小数。")
            return
        with st.container(border=True):
            col1, col2, col3 = st.columns([1.2, 1.1, 1.2])
            measures = suggest_measure_columns(df, limit=1)
            default_x = measures[0] if measures and measures[0] in numeric_fields else numeric_fields[0]
            with col1:
                x_key = f"hist_x_{version}"
                _ensure_choice(x_key, default_x, numeric_fields)
                x = st.selectbox("数值字段", options=numeric_fields, key=x_key)
            with col2:
                bins = st.slider("分箱数量", min_value=10, max_value=80, value=30, step=5, key=f"hist_bins_{version}")
            with col3:
                color_options = ["不分组"] + [
                    column for column in category_fields if 1 <= df[column].nunique(dropna=True) <= charts.MAX_HISTOGRAM_CATEGORIES
                ]
                color_key = f"hist_color_{version}"
                _ensure_choice(color_key, "不分组", color_options)
                color_choice = st.selectbox("分组着色（可选）", options=color_options, key=color_key)
            color = None if color_choice == "不分组" else color_choice
            fig = charts.histogram_figure(df, x, bins=bins, color=color)
            _plotly(fig)
            st.caption(
                f"展示「{x}」的分布情况：横轴为取值区间，纵轴为落入区间的记录频次"
                + (f"；颜色区分「{color}」。" if color else "。")
            )

    elif chart_type == "箱线图":
        if not numeric_fields:
            st.info("箱线图至少需要一个数值字段。可以到「数据清洗 → 类型转换」把文本列转换为小数。")
            return
        with st.container(border=True):
            col1, col2 = st.columns([1.2, 1.35])
            measures = suggest_measure_columns(df, limit=1)
            default_y = measures[0] if measures and measures[0] in numeric_fields else numeric_fields[0]
            with col1:
                y_key = f"box_y_{version}"
                _ensure_choice(y_key, default_y, numeric_fields)
                y = st.selectbox("数值字段（Y 轴）", options=numeric_fields, key=y_key)
            with col2:
                x_options = ["不分组"] + category_fields
                suggested = [column for column in suggest_group_columns(df, limit=1) if column in category_fields]
                default_x = suggested[0] if suggested else "不分组"
                x_key = f"box_x_{version}"
                _ensure_choice(x_key, default_x, x_options)
                x_choice = st.selectbox("分类字段（X 轴，可选）", options=x_options, key=x_key)
            x_field = None if x_choice == "不分组" else x_choice
            fig = charts.box_figure(df, y, x=x_field)
            _plotly(fig)
            st.caption(
                f"展示「{y}」的中位数、四分位区间与离群点"
                + (f"，并按「{x_field}」分组对比。" if x_field else "；未选择分类字段时展示整体分布。")
            )

    else:  # 环形图
        with st.container(border=True):
            col1, col2 = st.columns([1.5, 1.0])
            with col1:
                pie_fields = category_fields or all_columns
                suggested = [column for column in suggest_group_columns(df, limit=1) if column in pie_fields]
                default_x = suggested[0] if suggested else pie_fields[0]
                x_key = f"pie_x_{version}"
                _ensure_choice(x_key, default_x, pie_fields)
                x = st.selectbox("分类字段", options=pie_fields, key=x_key)
            with col2:
                top_label = st.selectbox("显示范围", options=list(TOP_N_PIE), index=1, key=f"pie_top_{version}")
            full_counts = category_counts(df, x, top_n=None)
            top_n = TOP_N_PIE[top_label]
            if top_n is None:
                top_n = max(1, len(full_counts))
            fig = charts.pie_figure(full_counts, top_n=top_n)
            _plotly(fig)
            st.caption(
                "环形图按记录数统计各类别占比；"
                + (f"展示频次最高的 {top_n} 个类别，其余合并为“其他”。" if top_n < len(full_counts) else "展示全部类别。")
            )


# ---------------------------------------------------------------------------
# Tab 6：导出结果
# ---------------------------------------------------------------------------


def render_export(df: pd.DataFrame, version: int) -> None:
    _section_header("导出结果", "清洗后的数据与分析结果可以单独下载，也可以打包成一个多工作表的 Excel 工作簿。")
    raw: pd.DataFrame | None = st.session_state.get("raw")
    filename = str(st.session_state.get("filename") or "")
    stem = _safe_stem(filename)
    row_count = len(df)
    excel_disabled = row_count > EXCEL_ROW_LIMIT

    overview = column_overview(df)
    summary = st.session_state.get("summary_result")
    if summary is None:
        numeric_fields = numeric_columns(df)
        if numeric_fields:
            summary = summarize_numeric(df, numeric_fields, DEFAULT_SUMMARY_METRICS)
    group_display = st.session_state.get("group_result")
    freq_display = st.session_state.get("freq_result")

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("当前数据", f"{row_count:,} 行 × {df.shape[1]} 列", border=True)
    kpi2.metric("清洗步骤", f"{len(st.session_state.get('undo') or [])} 步", border=True)
    kpi3.metric("Excel 导出上限", f"{EXCEL_ROW_LIMIT:,} 行", border=True)

    if excel_disabled:
        st.warning(
            f"当前数据有 {row_count:,} 行，超过 Excel 工作簿导出上限 {EXCEL_ROW_LIMIT:,} 行。"
            "CSV 导出不受影响；如需 Excel，请先在「数据清洗」中减少数据量，或改用 CSV。"
        )

    csv_data = _csv_export(df)
    excel_current_data = _excel_export({"当前数据": df}) if not excel_disabled else b""
    workbook_data = b""
    if not excel_disabled:
        sheets: dict[str, pd.DataFrame] = {
            "原始数据": raw if raw is not None else df,
            "当前数据": df,
            "字段概览": overview,
        }
        if summary is not None:
            sheets["汇总统计"] = summary
        if group_display is not None:
            sheets["分组汇总"] = group_display
        if freq_display is not None:
            sheets["分类频次"] = freq_display
        workbook_data = _excel_export(sheets)

    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            _sub_title("清洗后数据 · CSV")
            st.caption("UTF-8（带 BOM），用 Excel 双击打开中文不乱码；包含当前表头与全部行。")
            st.download_button(
                "下载 CSV",
                data=csv_data,
                file_name=f"{stem}_处理结果.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="dl_export_current_csv",
                on_click="ignore",
            )
    with col2:
        with st.container(border=True):
            _sub_title("当前数据 · Excel")
            st.caption("仅包含当前工作数据一个工作表，适合只需要干净明细的场景。")
            st.download_button(
                "下载 Excel",
                data=excel_current_data,
                file_name=f"{stem}_处理结果.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:",
                width="stretch",
                disabled=excel_disabled,
                key="dl_export_current_xlsx",
                on_click="ignore",
            )
    with col3:
        with st.container(border=True):
            _sub_title("完整分析工作簿 · Excel")
            st.caption("原始数据 + 当前数据 + 字段概览 + 汇总统计；已生成的分组汇总、归类频次也会一并写入。")
            st.download_button(
                "下载分析工作簿",
                data=workbook_data,
                file_name=f"{stem}_分析工作簿.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:",
                width="stretch",
                disabled=excel_disabled,
                key="dl_export_workbook",
                on_click="ignore",
            )

    included = ["原始数据", "当前数据", "字段概览"]
    if summary is not None:
        included.append("汇总统计")
    if group_display is not None:
        included.append("分组汇总")
    if freq_display is not None:
        included.append("分类频次")
    st.markdown(
        f'<div class="tf-tip">本次「完整分析工作簿」将包含：<b>{html.escape("、".join(included))}</b>。'
        "分组汇总与分类频次来自「分组统计」页最近一次生成的结果；如果希望包含它们，请先到该页确认字段与指标。"
        "统计汇总默认包含全部数值字段的核心指标。Excel 工作表自动设置表头样式、冻结首行、筛选与列宽。"
        "</div>",
        unsafe_allow_html=True,
    )

    st.caption("导出文件名会沿用数据源名称；示例数据导出为 sales_orders_分析工作簿.xlsx 等。导出内容只包含当前会话中的数据，不会上传到其他位置。")


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------

_init_state()

with st.sidebar:
    _render_sidebar()

_render_hero()
_show_flash()

working_df: pd.DataFrame | None = st.session_state.get("working")
if working_df is None:
    _render_welcome()
    st.stop()

current_version = int(st.session_state.get("version", 0))
tabs = st.tabs(TAB_LABELS, key="main_tabs", on_change="rerun")
for tab, label in zip(tabs, TAB_LABELS):
    if not tab.open:
        continue
    with tab:
        if label == TAB_OVERVIEW:
            render_overview(working_df)
        elif label == TAB_CLEAN:
            render_cleaning(working_df, current_version)
        elif label == TAB_SUMMARY:
            render_summary(working_df, current_version)
        elif label == TAB_GROUP:
            render_group(working_df, current_version)
        elif label == TAB_VISUAL:
            render_visualization(working_df, current_version)
        elif label == TAB_EXPORT:
            render_export(working_df, current_version)
