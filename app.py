"""表析 TableFlow —— Streamlit 表格数据处理工作台。

启动：streamlit run app.py
"""

from __future__ import annotations

import codecs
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
    decode_text,
    detect_delimiter,
    parse_table_bytes,
)
from tableflow.library import SCENE_CATEGORIES
from tableflow.preflight import (
    FileInfo,
    fields_frame,
    issue_frame,
    mask_sensitive_frame,
    section_digest,
    sections_frame,
)
from tableflow.samples import SAMPLE_DATASETS, SAMPLE_DIR, load_sample_data
from tableflow.workflow import (
    DEFAULT_STRATEGY,
    STRATEGY_OPTIONS,
    Briefing,
    GuidedResult,
    NeedOption,
    build_briefing,
    execute_need,
    select_need_for_goal,
)

# ---------------------------------------------------------------------------
# 页面配置与常量
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="表析 TableFlow · 表格数据处理工作台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

TAB_BRIEF = "首轮分析"
TAB_OVERVIEW = "数据总览"
TAB_CLEAN = "数据清洗"
TAB_SUMMARY = "统计汇总"
TAB_GROUP = "分组统计"
TAB_VISUAL = "可视化"
TAB_EXPORT = "导出结果"
TAB_LABELS = [TAB_BRIEF, TAB_OVERVIEW, TAB_CLEAN, TAB_SUMMARY, TAB_GROUP, TAB_VISUAL, TAB_EXPORT]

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

APP_CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"
WORKFLOW_CSS_PATH = Path(__file__).resolve().parent / "assets" / "workflow.css"
st.markdown(
    "<style>"
    + APP_CSS_PATH.read_text(encoding="utf-8")
    + WORKFLOW_CSS_PATH.read_text(encoding="utf-8")
    + "</style>",
    unsafe_allow_html=True,
)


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
        "file_meta": None,
        "upload_sheets": {},
        "upload_meta": None,
        "dataset_id": 0,
        "briefing": None,
        "briefing_dataset_id": None,
        "selected_need_id": None,
        "need_stage": None,
        "guided_result": None,
        "pending_clean": None,
        "clean_log": [],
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


def _detect_text_encoding(data: bytes) -> str:
    """与 tableflow.file_io 相同的编码探测，放在界面层以兼容模块热重载后的旧缓存。"""
    if not data:
        return "未识别"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        candidates = ("utf-16", "utf-8-sig", "utf-8", "gb18030", "big5", "latin-1")
    else:
        candidates = ("utf-8-sig", "utf-8", "gb18030", "big5", "latin-1")
    for encoding in candidates:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" in text:
            continue
        return encoding
    return "未识别"


@st.cache_data(show_spinner=False, max_entries=8)
def _file_format_info(data: bytes, filename: str) -> tuple[str, str, str]:
    """返回 (文件类型, 编码, 分隔符) 的展示文案；只用于读取识别报告。"""
    suffix = Path(filename or "").suffix.lower()
    type_labels = {".xlsx": "XLSX 工作簿", ".csv": "CSV 文本", ".tsv": "TSV 文本", ".txt": "TXT 文本"}
    file_type = type_labels.get(suffix, "表格文件")
    if suffix == ".xlsx":
        return file_type, "不适用（XLSX 二进制）", "不适用（XLSX）"
    encoding_labels = {
        "utf-8-sig": "UTF-8（带 BOM）",
        "utf-8": "UTF-8",
        "gb18030": "GB18030",
        "big5": "Big5",
        "latin-1": "Latin-1（回退，中文可能乱码，需确认）",
        "utf-16": "UTF-16",
    }
    delimiter_labels = {",": "逗号 (,)", ";": "分号 (;)", "\t": "制表符 (Tab)", "|": "竖线 (|)"}
    try:
        encoding = _detect_text_encoding(data)
        separator = detect_delimiter(decode_text(data), suffix)
    except Exception:
        return file_type, "未识别", "未识别"
    return (
        file_type,
        encoding_labels.get(encoding, encoding),
        delimiter_labels.get(separator, repr(separator)),
    )


def _build_file_meta(
    *,
    filename: str,
    source_kind: str,
    sheets: dict[str, pd.DataFrame],
    active_sheet: str,
    file_type: str,
    encoding: str,
    delimiter: str,
) -> dict[str, Any]:
    return {
        "filename": filename,
        "source_kind": source_kind,
        "file_type": file_type,
        "encoding": encoding,
        "delimiter": delimiter,
        "sheet_names": list(sheets),
        "active_sheet": active_sheet,
        "header_row": 1,
        "sheet_details": {
            name: {"rows": len(frame), "columns": frame.shape[1]} for name, frame in sheets.items()
        },
    }


def _current_file_info() -> FileInfo:
    meta = st.session_state.get("file_meta") or {}
    sheets: dict[str, pd.DataFrame] = st.session_state.get("sheets") or {}
    raw: pd.DataFrame | None = st.session_state.get("raw")
    active = st.session_state.get("active_sheet") or meta.get("active_sheet")
    if not active:
        active = next(iter(meta.get("sheet_names") or sheets), "数据")
    rows = len(raw) if raw is not None else 0
    details = dict(meta.get("sheet_details") or {})
    if raw is not None:
        details.setdefault(active, {"rows": rows, "columns": raw.shape[1]})
    if active in details:
        rows = int(details[active].get("rows", rows))
        columns = int(details[active].get("columns", raw.shape[1] if raw is not None else 0))
    elif raw is not None:
        columns = raw.shape[1]
    else:
        columns = 0
    source_kind = meta.get("source_kind") or st.session_state.get("source_kind") or "upload"
    return FileInfo(
        filename=str(meta.get("filename") or st.session_state.get("filename") or "当前数据"),
        file_type=str(meta.get("file_type") or "表格文件"),
        encoding=str(meta.get("encoding") or "未识别"),
        delimiter=str(meta.get("delimiter") or "未识别"),
        sheet_names=list(meta.get("sheet_names") or list(sheets) or ([active] if active else ["数据"])),
        active_sheet=str(active or "数据"),
        rows=rows,
        columns=columns,
        source_kind=str(source_kind),
        header_row=int(meta.get("header_row") or 1),
        sheet_details=details,
    )


def _ensure_briefing() -> Briefing | None:
    raw: pd.DataFrame | None = st.session_state.get("raw")
    if raw is None:
        return None
    briefing = st.session_state.get("briefing")
    if briefing is None or st.session_state.get("briefing_dataset_id") != st.session_state.get("dataset_id"):
        briefing = build_briefing(raw, _current_file_info())
        st.session_state.briefing = briefing
        st.session_state.briefing_dataset_id = st.session_state.get("dataset_id")
    return briefing


def _clean_log_frame() -> pd.DataFrame:
    rows = st.session_state.get("clean_log") or []
    columns = ["步骤", "操作说明", "行数变化", "列数变化"]
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


def _clear_results() -> None:
    st.session_state.summary_result = None
    st.session_state.group_result = None
    st.session_state.freq_result = None
    st.session_state.group_last_columns = []
    st.session_state.selected_need_id = None
    st.session_state.need_stage = None
    st.session_state.guided_result = None


def _set_dataset(
    df: pd.DataFrame,
    *,
    raw_label: str,
    source_kind: str,
    filename: str,
    sheets: dict[str, pd.DataFrame] | None = None,
    active_sheet: str | None = None,
    file_meta: dict[str, Any] | None = None,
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
    st.session_state.file_meta = file_meta
    st.session_state.undo = []
    st.session_state.pending_clean = None
    st.session_state.clean_log = []
    st.session_state.briefing = None
    st.session_state.briefing_dataset_id = None
    st.session_state.dataset_id = int(st.session_state.get("dataset_id", 0)) + 1
    st.session_state.version = int(st.session_state.get("version", 0)) + 1
    _clear_results()
    st.session_state["main_tabs"] = TAB_BRIEF


def _clear_dataset() -> None:
    st.session_state.raw = None
    st.session_state.working = None
    st.session_state.raw_label = ""
    st.session_state.source_kind = None
    st.session_state.filename = ""
    st.session_state.file_meta = None
    st.session_state.active_sheet = None
    st.session_state.sheets = {}
    st.session_state.sheet_names = []
    st.session_state.undo = []
    st.session_state.pending_clean = None
    st.session_state.clean_log = []
    st.session_state.briefing = None
    st.session_state.briefing_dataset_id = None
    st.session_state.dataset_id = int(st.session_state.get("dataset_id", 0)) + 1
    st.session_state.version = int(st.session_state.get("version", 0)) + 1
    _clear_results()


def _load_sample_cb(sample_key: str) -> None:
    meta = SAMPLE_DATASETS[sample_key]
    try:
        df = _load_sample_cached(sample_key)
        sample_path = SAMPLE_DIR / meta["filename"]
        file_type, encoding, delimiter = _file_format_info(sample_path.read_bytes(), sample_path.name)
    except Exception as exc:  # 打包资源缺失等异常要在界面上给出提示
        st.session_state.flash = ("error", f"示例数据加载失败：{exc}")
        return
    file_meta = _build_file_meta(
        filename=meta["filename"],
        source_kind="sample",
        sheets={"数据": df},
        active_sheet="数据",
        file_type=file_type,
        encoding=encoding,
        delimiter=delimiter,
    )
    _set_dataset(
        df,
        raw_label=meta["title"],
        source_kind="sample",
        filename=meta["filename"],
        file_meta=file_meta,
    )
    st.session_state.flash = ("success", f"已载入「{meta['title']}」：{len(df):,} 行 × {df.shape[1]} 列。下一步：查看首轮分析报告与候选需求。")


def _use_upload_cb() -> None:
    sheets: dict[str, pd.DataFrame] = st.session_state.get("upload_sheets") or {}
    upload_name = st.session_state.get("upload_name")
    upload_meta = st.session_state.get("upload_meta")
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
        file_meta=upload_meta,
    )
    st.session_state.flash = ("info", f"已切换回上传文件「{upload_name}」（工作表：{sheet}）。")


def _switch_sheet_cb() -> None:
    sheet = st.session_state.get("sheet_choice")
    sheets: dict[str, pd.DataFrame] = st.session_state.get("upload_sheets") or {}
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
        file_meta=st.session_state.get("upload_meta"),
    )
    st.session_state.flash = ("info", f"已切换到工作表「{sheet}」。首轮报告已按新工作表重新生成。")


def _reset_cb() -> None:
    raw = st.session_state.get("raw")
    if raw is None:
        return
    st.session_state.working = raw.copy(deep=True)
    st.session_state.undo = []
    st.session_state.clean_log = []
    st.session_state.pending_clean = None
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
    log = list(st.session_state.get("clean_log") or [])
    if log:
        log.pop()
    st.session_state.clean_log = log
    st.session_state.pending_clean = None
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
    file_type, encoding, delimiter = _file_format_info(data, uploaded.name)
    upload_meta = _build_file_meta(
        filename=uploaded.name,
        source_kind="upload",
        sheets=sheets,
        active_sheet=first_sheet,
        file_type=file_type,
        encoding=encoding,
        delimiter=delimiter,
    )
    st.session_state.upload_sheets = sheets
    st.session_state.upload_meta = upload_meta
    _set_dataset(
        sheets[first_sheet],
        raw_label=label,
        source_kind="upload",
        filename=uploaded.name,
        sheets=sheets,
        active_sheet=first_sheet,
        file_meta=upload_meta,
    )
    st.session_state.flash = (
        "success",
        f"已读取「{uploaded.name}」：{len(sheets[first_sheet]):,} 行 × {sheets[first_sheet].shape[1]} 列。下一步：查看首轮分析报告与候选需求。",
    )
    st.rerun()


def _commit_outcome(outcome: CleanResult, title: str = "清洗方案") -> None:
    """把一次清洗结果提交到工作数据；未变化时只提示。"""
    if not outcome.changed:
        st.session_state.flash = ("info", outcome.message)
        st.rerun()
        return
    before = st.session_state.working
    undo = st.session_state.undo
    undo.append(before)
    if len(undo) > MAX_UNDO:
        undo.pop(0)
    st.session_state.undo = undo
    after = outcome.df.reset_index(drop=True)
    st.session_state.working = after
    log = list(st.session_state.get("clean_log") or [])
    log.append(
        {
            "步骤": len(log) + 1,
            "操作说明": outcome.message,
            "行数变化": f"{len(before):,} → {len(after):,}",
            "列数变化": f"{before.shape[1]} → {after.shape[1]}",
        }
    )
    st.session_state.clean_log = log
    st.session_state.pending_clean = None
    st.session_state.version = int(st.session_state.get("version", 0)) + 1
    _clear_results()
    st.session_state.flash = ("success", f"已确认并应用「{title}」：{outcome.message}")
    st.rerun()


def _run_clean(operation: Callable[[], CleanResult], title: str = "清洗方案") -> None:
    """先计算并暂存清洗结果，等用户确认后才提交；不直接改动工作数据。"""
    try:
        outcome = operation()
    except ValueError as exc:
        st.error(str(exc))
        return
    if not outcome.changed:
        st.session_state.flash = ("info", outcome.message)
        st.rerun()
        return
    st.session_state.pending_clean = {
        "title": title,
        "rule": outcome.message,
        "df": outcome.df.reset_index(drop=True),
        "before_rows": int(len(st.session_state.working)),
        "before_cols": int(st.session_state.working.shape[1]),
    }
    st.rerun()


def _confirm_pending_cb() -> None:
    pending = st.session_state.get("pending_clean")
    if not pending:
        return
    _commit_outcome(
        CleanResult(df=pending["df"], changed=True, message=pending["rule"]),
        title=str(pending.get("title") or "清洗方案"),
    )


def _cancel_pending_cb() -> None:
    st.session_state.pending_clean = None
    st.session_state.flash = ("info", "已取消待确认的清洗方案，数据未改动。")
    st.rerun()


def _select_need_cb(need_id: int) -> None:
    st.session_state.selected_need_id = int(need_id)
    st.session_state.need_stage = "confirm"
    st.session_state.guided_result = None


def _restart_need_cb() -> None:
    st.session_state.need_stage = "confirm"
    st.session_state.guided_result = None


def _clear_need_cb() -> None:
    st.session_state.selected_need_id = None
    st.session_state.need_stage = None
    st.session_state.guided_result = None


def _goto_brief_cb() -> None:
    st.session_state["main_tabs"] = TAB_BRIEF


def _select_need_from_number_cb() -> None:
    need_id = st.session_state.get("need_select")
    if need_id is not None:
        _select_need_cb(int(need_id))


def _select_need_from_goal_cb() -> None:
    briefing: Briefing | None = st.session_state.get("briefing")
    goal = str(st.session_state.get("goal_text") or "").strip()
    if briefing is None:
        return
    matched = select_need_for_goal(briefing.needs, goal)
    if matched is None:
        st.session_state.flash = (
            "warning",
            "没有在当前 3-8 个可执行需求中匹配到你的补充目标。请点击上方任一按钮，或换一种说法（如“趋势”“排名”“异常值”“透视”）。",
        )
        return
    _select_need_cb(matched.id)
    st.session_state.flash = ("info", f"已按补充目标匹配到【{matched.id}】：{matched.need}")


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


def _quality_status(level: str, message: str) -> tuple[str, str]:
    """把体检结论文案映射为粉彩状态标签（文案与颜色）。"""
    if level == "success":
        return "健康", "tf-tag-mint"
    if "完全重复" in message:
        return "需去重", "tf-tag-pink"
    if "缺失率达到" in message:
        return "高缺失", "tf-tag-pink"
    if "缺失值" in message:
        return "有缺失", "tf-tag-lemon"
    if "只有一个取值" in message:
        return "常量列", "tf-tag-sky"
    return "需关注", "tf-tag-lemon"


def _quality_card_html(notes: list[tuple[str, str]]) -> str:
    warning_count = sum(1 for level, _ in notes if level != "success")
    summary = f"{warning_count} 项需处理" if warning_count else "状态良好"
    summary_class = "tf-tag-lemon" if warning_count else "tf-tag-mint"
    rows = []
    for level, message in notes:
        label, tag_class = _quality_status(level, message)
        rows.append(
            '<div class="tf-insight-row">'
            f'<span class="tf-tag {tag_class}">{label}</span>'
            f'<span class="tf-insight-text">{html.escape(message)}</span>'
            "</div>"
        )
    return (
        '<div class="tf-insight-card">'
        f'<div class="tf-insight-head"><span class="tf-insight-title">体检结论</span>'
        f'<span class="tf-tag {summary_class}">{summary}</span></div>'
        + "".join(rows)
        + "</div>"
    )


def _status_tag_class(status: str) -> str:
    return {"正常": "tf-tag-mint", "需确认": "tf-tag-lemon", "异常": "tf-tag-pink"}.get(status, "tf-tag-sky")


def _render_scene_library(expanded: bool = False) -> None:
    """完整展示 6 大类场景库；只展示，不删减。"""
    with st.expander("应用场景库 · 6 大类 / 31 个场景（完整保留）", expanded=expanded):
        for category, scenes in SCENE_CATEGORIES:
            chips = "".join(f'<span class="tf-scene-chip">{html.escape(scene)}</span>' for scene in scenes)
            st.markdown(
                '<div class="tf-scene-cat">'
                f'<div class="tf-scene-cat-name">{html.escape(category)}</div>'
                f'<div class="tf-scene-row">{chips}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        st.caption("场景库名称保持完整；首轮匹配只从库中挑选最相关的 1-3 个，并说明命中的字段或内容依据。")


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


def _render_welcome() -> None:
    _section_header("从表格到结论，只需要四步", "不需要写代码，也不用安装 Excel 插件；在浏览器里完成一次完整的数据处理流程。")
    st.markdown(
        """
        <div class="tf-steps">
          <div class="tf-step">
            <div class="tf-step-no step-purple">01</div>
            <h4>导入数据</h4>
            <p>在左侧上传 CSV、TSV、TXT 或 XLSX 文件，也可以直接载入内置销售 / 员工绩效示例。</p>
          </div>
          <div class="tf-step">
            <div class="tf-step-no step-mint">02</div>
            <h4>先报告，再确认清洗</h4>
            <p>自动生成读取、字段、质量、转换与校验报告；每条清洗规则先预览影响、由你确认后再应用。</p>
          </div>
          <div class="tf-step">
            <div class="tf-step-no step-sky">03</div>
            <h4>统计与分析</h4>
            <p>一键计算汇总、均值、最值、标准差；按分类字段分组聚合，或统计归类频次与占比。</p>
          </div>
          <div class="tf-step">
            <div class="tf-step-no step-peach">04</div>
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
              <span class="tf-capability tf-cap-purple">首轮预处理报告</span>
              <span class="tf-capability tf-cap-mint">31 个应用场景匹配</span>
              <span class="tf-capability tf-cap-sky">按钮式候选需求</span>
              <span class="tf-capability tf-cap-peach">先确认后清洗</span>
              <span class="tf-capability tf-cap-lav">问题清单与变更记录</span>
              <span class="tf-capability">描述统计</span>
              <span class="tf-capability">分组求和 / 均值 / 最值</span>
              <span class="tf-capability">归类频次与占比</span>
              <span class="tf-capability">6 种图表</span>
              <span class="tf-capability">Excel 多表导出</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="tf-tip">
          <b>使用方式：</b>上传后先看「首轮分析」的 5 部分报告，不自动清洗；在 3-8 个候选需求中点击一个按钮并确认清洗策略，才会在独立分析副本上执行。
          所有操作都会说明规则、保留原始数据并可回退。
        </div>
        """,
        unsafe_allow_html=True,
    )

    _section_header(
        "应用场景库",
        "6 大类别、31 个场景全部保留；首轮分析会自动匹配其中最相关的 1-3 个，并给出字段依据。",
    )
    _render_scene_library(expanded=True)

    st.markdown(
        """
        <div class="tf-tip">
          <b>数据安全提示：</b>所有文件只在当前 Streamlit 会话的内存中处理，不会写入磁盘，也不会发送给第三方。
          刷新页面或关闭标签页后，当前会话的数据与清洗步骤会被清空；请及时导出结果。疑似敏感字段会在首轮样例中脱敏显示。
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
        st.session_state.upload_sheets = {}
        st.session_state.upload_meta = None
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
        and st.session_state.get("upload_sheets")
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
        source_tag_class = "tf-tag-sky" if st.session_state.get("source_kind") == "sample" else "tf-tag-lav"
        applied_steps = len(st.session_state.get("undo") or [])
        status_label = f"已清洗 {applied_steps} 步" if applied_steps else "尚未清洗"
        status_tag_class = "tf-tag-mint" if applied_steps else "tf-tag-lemon"
        st.markdown(
            f"""
            <div class="tf-side-card">
              <div class="tf-side-file">{html.escape(str(st.session_state.get('raw_label') or '当前数据'))}</div>
              <div class="tf-side-tags">
                <span class="tf-tag {source_tag_class}">{source_label}</span>
                <span class="tf-tag {status_tag_class}">{status_label}</span>
              </div>
              <div class="tf-side-stats">
                <div class="tf-side-stat"><b>{len(working):,}</b><span>行</span></div>
                <div class="tf-side-stat"><b>{working.shape[1]}</b><span>字段</span></div>
                <div class="tf-side-stat"><b>{missing_cells:,}</b><span>缺失</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "查看首轮分析与可选需求",
            key="side_brief_btn",
            icon=":material/assignment:",
            width="stretch",
            on_click=_goto_brief_cb,
        )

    with st.expander("使用小贴士", expanded=False):
        st.markdown(
            "- **先报告后清洗**：上传后先在「首轮分析」查看读取识别、字段识别、质量检查与问题清单。\n"
            "- **先确认再执行**：手动清洗和按钮式需求都会先显示规则与影响范围，确认后才改动数据。\n"
            "- **每一步都可撤销**：清洗操作最多保留 8 步撤销记录；恢复原始数据会清空撤销栈与变更记录。\n"
            "- **统计跟随工作数据**：统计、分组和图表基于清洗后的当前数据，导出也包含原始数据与清洗记录。\n"
            "- **Excel 导出上限**：工作簿最多导出 50,000 行；更大的数据请使用 CSV。"
        )

    st.markdown(
        '<div class="tf-side-foot">数据仅在当前会话内存中处理，不写入磁盘、不发送给第三方。<br>刷新或关闭页面后会话会被清空。</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tab 0：首轮分析（先识别、先报告、先给选项）
# ---------------------------------------------------------------------------


def _find_need(briefing: Briefing, need_id: int | None) -> NeedOption | None:
    if need_id is None:
        return None
    return next((need for need in briefing.needs if need.id == int(need_id)), None)


def _render_report_card(section: Any) -> None:
    items = "".join(f"<li>{html.escape(str(item))}</li>" for item in section.items)
    status_class = _status_tag_class(section.status)
    st.markdown(
        '<div class="tf-report-card">'
        '<div class="tf-report-head">'
        '<div class="tf-report-heading">'
        f'<span class="tf-report-no">{int(section.index):02d}</span>'
        f'<span class="tf-report-title">{html.escape(section.title)}</span>'
        "</div>"
        f'<span class="tf-tag {status_class}">{html.escape(section.status)}</span>'
        "</div>"
        f'<ul class="tf-report-items">{items}</ul>'
        "</div>",
        unsafe_allow_html=True,
    )


def _render_file_summary(briefing: Briefing) -> None:
    report = briefing.report
    file = report.file
    _section_header(
        "1 · 文件识别摘要",
        "文件、工作表、行列数、字段列表、脱敏样例与主键候选都在这里；这一阶段只读取，不修改任何数据。",
    )
    real_issue_count = len(report.issues)
    if report.quality.overall_status == "异常":
        quality_tag_class = "tf-tag-pink"
    elif report.quality.overall_status == "需确认":
        quality_tag_class = "tf-tag-lemon"
    else:
        quality_tag_class = "tf-tag-mint"
    tags = [
        ('tf-tag-sky', '内置示例' if file.source_kind == 'sample' else '上传文件'),
        ('tf-tag-lav', file.file_type),
        ('tf-tag-mint', f'{file.rows:,} 行 × {file.columns} 列'),
        (quality_tag_class, f'质量问题 {real_issue_count} 项'),
    ]
    if report.sensitive_fields:
        tags.append(('tf-tag-pink', f'疑似敏感字段 {len(report.sensitive_fields)} 个'))
    tag_html = "".join(f'<span class="tf-tag {cls}">{html.escape(text)}</span>' for cls, text in tags)
    st.markdown(f'<div class="tf-file-strip">{tag_html}</div>', unsafe_allow_html=True)

    with st.container(border=True):
        left, right = st.columns([1.18, 1.05], gap="medium")
        with left:
            if "XLSX" in file.file_type:
                sheet_names = "、".join(file.sheet_names) or "（未提供）"
                sheet_text = f"{sheet_names}（当前分析：{file.active_sheet}）"
            else:
                sheet_text = f"不适用（文本文件按单表解析，逻辑表：{file.active_sheet}）"
            file_lines = [
                f"<span><b>文件：</b>{html.escape(file.filename)}</span>",
                f"<span><b>工作表：</b>{html.escape(sheet_text)}</span>",
                f"<span><b>表头行：</b>第 {file.header_row} 行</span>",
                f"<span><b>数据区域：</b>{html.escape(file.data_area)}</span>",
                f"<span><b>编码 / 分隔符：</b>{html.escape(file.encoding)} / {html.escape(file.delimiter)}</span>",
            ]
            st.markdown(f'<div class="tf-file-line">{"".join(file_lines)}</div>', unsafe_allow_html=True)

            field_chips = "".join(
                f'<span class="tf-field-chip">{html.escape(profile.name)}<span>{html.escape(profile.role)}</span></span>'
                for profile in report.fields
            )
            st.markdown('<div class="tf-need-hint"><b>字段列表（全部）</b></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="tf-field-chips">{field_chips}</div>', unsafe_allow_html=True)

            if report.key_candidates:
                key_text = "；".join(
                    f"「{html.escape(candidate.field)}」唯一率 {candidate.unique_ratio:.1f}%"
                    + (f"、重复 {candidate.duplicate_rows} 行" if candidate.duplicate_rows else "")
                    + (f"、缺失 {candidate.missing} 行" if candidate.missing else "")
                    for candidate in report.key_candidates
                )
                key_text += "（候选，需确认）"
            else:
                key_text = "未识别到明显的单字段主键候选；可能是多字段组合键，需你确认。"
            st.markdown(
                f'<div class="tf-file-line"><b>主键 / 唯一键候选：</b>{key_text}</div>',
                unsafe_allow_html=True,
            )
            if report.sensitive_fields:
                st.markdown(
                    '<div class="tf-privacy-inline"><b>隐私提示：</b>疑似敏感字段 '
                    + "、".join(f"「{html.escape(name)}」" for name in report.sensitive_fields)
                    + ' 在样例与字段示例中已脱敏；分享或外发前请再次确认。</div>',
                    unsafe_allow_html=True,
                )
        with right:
            st.caption(f"前 {min(3, len(report.preview))} 行样例；宽表可在表格内横向滚动。")
            st.dataframe(
                report.preview,
                width="stretch",
                hide_index=True,
                height=min(230, 44 + 35 * max(1, len(report.preview))),
            )
            if report.masked_preview_fields:
                st.caption("已脱敏字段：" + "、".join(f"「{name}」" for name in report.masked_preview_fields))
            else:
                st.caption("未检测到需要脱敏的字段。")


def _render_preflight_tiles(report: Any) -> None:
    """四个高价值指标：缺失、重复、异常、主键候选。"""
    quality = report.quality
    key_candidate = report.key_candidates[0] if report.key_candidates else None
    tiles = [
        {
            "label": "缺失单元格",
            "value": f"{quality.missing_cells:,}",
            "unit": "格",
            "sub": f"{quality.missing_fields} 个字段 · {quality.missing_rate:.2f}%",
            "tone": "amber" if quality.missing_cells else "mint",
            "tag": "需确认" if quality.missing_cells else "正常",
            "tag_class": "tf-tag-lemon" if quality.missing_cells else "tf-tag-mint",
        },
        {
            "label": "完全重复",
            "value": f"{quality.duplicate_rows:,}",
            "unit": "行",
            "sub": f"重复率 {quality.duplicate_rate:.2f}%",
            "tone": "pink" if quality.duplicate_rows else "mint",
            "tag": "异常" if quality.duplicate_rows else "正常",
            "tag_class": "tf-tag-pink" if quality.duplicate_rows else "tf-tag-mint",
        },
        {
            "label": "IQR 异常",
            "value": f"{quality.outlier_cells:,}",
            "unit": "格",
            "sub": f"涉及 {quality.outlier_fields} 个数值字段",
            "tone": "amber" if quality.outlier_cells else "mint",
            "tag": "需确认" if quality.outlier_cells else "正常",
            "tag_class": "tf-tag-lemon" if quality.outlier_cells else "tf-tag-mint",
        },
        {
            "label": "主键候选",
            "value": html.escape(key_candidate.field) if key_candidate else "未识别",
            "unit": "",
            "sub": (
                f"唯一率 {key_candidate.unique_ratio:.1f}% · 需确认"
                if key_candidate
                else "需确认业务主键或多字段组合"
            ),
            "tone": "purple" if key_candidate else "sky",
            "tag": "候选" if key_candidate else "未识别",
            "tag_class": "tf-tag-lav" if key_candidate else "tf-tag-sky",
        },
    ]
    cards = []
    for tile in tiles:
        unit_html = f'<small>{html.escape(tile["unit"])}</small>' if tile["unit"] else ""
        value_class = "tf-stat-value tf-stat-text" if tile["label"] == "主键候选" else "tf-stat-value"
        cards.append(
            f'<div class="tf-stat-tile tf-tile-{tile["tone"]}">'
            f'<div class="tf-stat-head"><span>{tile["label"]}</span>'
            f'<span class="tf-tag {tile["tag_class"]}">{tile["tag"]}</span></div>'
            f'<div class="{value_class}">{tile["value"]} {unit_html}</div>'
            f'<div class="tf-stat-sub">{html.escape(tile["sub"])}</div>'
            "</div>"
        )
    st.markdown(f'<div class="tf-stat-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _render_preprocess_report(briefing: Briefing) -> None:
    report = briefing.report
    _section_header(
        "2 · 数据预处理报告",
        "先看 4 个关键数字，再读九项速览；完整九项明细、问题清单与字段识别表已收起，需要时展开即可。",
    )
    st.caption("状态标签：薄荷绿 = 正常，琥珀色 = 需确认，粉红色 = 异常。所有结论均来自当前表格的实际检查。")

    _render_preflight_tiles(report)

    digest = section_digest(report, clean_steps=len(st.session_state.get("clean_log") or []))
    rows = []
    for item in digest:
        status_class = _status_tag_class(item["status"])
        rows.append(
            '<div class="tf-prep-row">'
            f'<span class="tf-report-no">{int(item["index"]):02d}</span>'
            '<div class="tf-prep-main">'
            f'<span class="tf-prep-title">{html.escape(item["title"])}</span>'
            f'<span class="tf-prep-summary">{html.escape(item["summary"])}</span>'
            "</div>"
            f'<span class="tf-tag {status_class}">{html.escape(item["status"])}</span>'
            "</div>"
        )
    st.markdown(
        '<div class="tf-prep-card"><div class="tf-prep-list">' + "".join(rows) + "</div></div>",
        unsafe_allow_html=True,
    )
    if report.sensitive_fields:
        st.markdown(
            '<div class="tf-privacy-inline"><b>隐私提示：</b>检测到疑似敏感字段 '
            + "、".join(f"「{html.escape(name)}」" for name in report.sensitive_fields)
            + "；样例与预览已脱敏，分享前请再次确认。</div>",
            unsafe_allow_html=True,
        )

    with st.expander("查看完整 9 项预处理报告（全部明细）", expanded=False):
        cols = st.columns(2)
        for index, section in enumerate(report.sections):
            with cols[index % 2]:
                _render_report_card(section)

    issues = issue_frame(report.issues)
    with st.expander(f"查看完整问题清单（{len(report.issues)} 项，含需用户确认标记）", expanded=False):
        if issues.empty:
            st.success("未发现缺失、重复、异常值、格式 / 枚举 / 逻辑冲突或隐私提示。")
        else:
            st.dataframe(
                issues,
                width="stretch",
                hide_index=True,
                height=min(620, 44 + 35 * len(issues)),
            )
            st.caption("“需用户确认”为“是”的项目，未确认前不会自动执行任何处理；隐私提示只给建议，不做自动脱敏覆盖。")

    with st.expander(f"查看字段识别表（全部 {len(report.fields)} 个字段）", expanded=False):
        st.dataframe(
            fields_frame(report.fields),
            width="stretch",
            hide_index=True,
            height=min(620, 44 + 35 * max(1, len(report.fields))),
        )
        st.caption("字段角色为规则识别结果；单位只从字段名中的明确标注读取，未标注时显示“未标注”，不猜测。")


def _render_scene_matching(briefing: Briefing) -> None:
    _section_header(
        "3 · 应用场景匹配",
        "从下方完整场景库中匹配最相关的 1-3 个；业务场景依据字段 / 内容命中，结构推荐会明确标注。",
    )
    matches = briefing.scenes
    if not matches:
        st.warning("暂时无法匹配场景，请补充数据后重试。")
        return
    cols = st.columns(len(matches))
    for index, match in enumerate(matches):
        with cols[index]:
            if match.generic:
                tag_class, tag_text = "tf-tag-sky", "结构推荐"
            else:
                tag_class, tag_text = "tf-tag-lav", "业务匹配"
            rank_text = "最匹配" if index == 0 else ("次匹配" if index == 1 else "补充匹配")
            basis = html.escape(match.reason)
            if match.matched_keywords:
                basis += "<br><span class='tf-scene-rank'>命中关键词：" + html.escape("、".join(match.matched_keywords[:8])) + "</span>"
            if match.generic:
                basis += "<br><span class='tf-scene-rank'>这是基于字段结构的通用推荐，不代表已识别出具体业务。</span>"
            st.markdown(
                '<div class="tf-scene-match-card">'
                f'<div class="tf-scene-match-top"><span class="tf-scene-rank">{rank_text}</span>'
                f'<span class="tf-tag {tag_class}">{tag_text}</span></div>'
                f'<div class="tf-scene-name">{html.escape(match.full_name)}</div>'
                f'<div class="tf-scene-basis">{basis}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
    st.caption("匹配只说明哪些字段与场景相似；若不符合你的实际业务，请通过下方澄清问题或补充目标说明。")
    _render_scene_library(expanded=False)


def _render_needs(briefing: Briefing) -> None:
    _section_header(
        "4 · 可选需求（按钮 / 提示词）",
        "3-8 个可执行需求已按匹配度排序。点击按钮后再确认清洗策略；也可以复制提示词，或按编号选择。",
    )
    selected_id = st.session_state.get("selected_need_id")
    cols = st.columns(2)
    for index, need in enumerate(briefing.needs):
        with cols[index % 2]:
            with st.container(border=True):
                st.button(
                    need.button_label,
                    key=f"need_btn_{need.id}",
                    width="stretch",
                    type="primary" if selected_id == need.id else "secondary",
                    help="点击后进入需求确认与清洗策略确认；确认前不会执行。",
                    on_click=_select_need_cb,
                    args=(need.id,),
                )
                st.markdown('<div class="tf-need-card-caption">可复制提示词</div>', unsafe_allow_html=True)
                st.code(need.prompt, language=None)
    st.caption(
        f"当前给出 {len(briefing.needs)} 个候选需求（要求 3-8 个），每个按钮对应一个可执行需求；提示词可直接复制到对话中使用。"
    )

    with st.expander("也可以按编号选择 / 补充目标", expanded=False):
        id_options = [need.id for need in briefing.needs]
        if id_options:
            select_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
            with select_col:
                st.selectbox(
                    "按按钮编号选择",
                    options=id_options,
                    format_func=lambda need_id: next(
                        (f"【{need.id}】{need.need}" for need in briefing.needs if need.id == need_id),
                        f"【{need_id}】",
                    ),
                    key="need_select",
                )
            with button_col:
                st.button(
                    "按编号选择",
                    key="need_use_number_btn",
                    width="stretch",
                    on_click=_select_need_from_number_cb,
                )
        goal_col, goal_button_col = st.columns([3, 1], vertical_alignment="bottom")
        with goal_col:
            st.text_input(
                "补充目标（会匹配上方候选需求）",
                key="goal_text",
                placeholder="例如：按区域看销售额的趋势、按部门排名、检查异常值",
            )
        with goal_button_col:
            st.button(
                "按目标匹配",
                key="goal_match_btn",
                width="stretch",
                on_click=_select_need_from_goal_cb,
            )
        st.caption("补充目标只会匹配上方 3-8 个可执行需求；匹配不到时会提示，不会声称执行未实现的需求。")


def _render_guided_confirm(briefing: Briefing, need: NeedOption) -> None:
    report = briefing.report
    raw: pd.DataFrame | None = st.session_state.get("raw")
    if raw is None:
        st.warning("原始数据快照不可用，请重新载入或上传数据。")
        return
    scope = [field for field in need.params.get("scope_fields", []) if field in raw.columns]
    scope_text = "、".join(f"「{html.escape(str(field))}」" for field in scope) if scope else "无"
    scope_more = "（其余字段不纳入本次清洗）" if len(scope) < raw.shape[1] else ""

    with st.container(border=True):
        st.markdown('<div class="tf-guide-heading">需求确认与清洗策略：确认后才会执行</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="tf-guide-restate">'
            f'<div class="tf-guide-row"><b>场景</b><span>{html.escape(need.scene)}</span></div>'
            f'<div class="tf-guide-row"><b>需求</b><span>{html.escape(need.need)}</span></div>'
            f'<div class="tf-guide-row"><b>预期输出</b><span>{html.escape(need.output)}</span></div>'
            f'<div class="tf-guide-row"><b>输出口径</b><span>{html.escape(need.caliber)}</span></div>'
            f'<div class="tf-guide-row"><b>涉及字段</b><span>{scope_text}{scope_more}</span></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="tf-guide-note">'
            f"首轮预处理摘要：{raw.shape[0]:,} 行 × {raw.shape[1]} 列；缺失 {report.quality.missing_cells:,} 格"
            f"（{report.quality.missing_rate:.2f}%）；重复 {report.quality.duplicate_rows:,} 行；"
            f"问题 / 提示 {len(report.issues)} 项；完整报告见上方。<br>"
            "本次按按钮执行的分析基于<b>原始上传快照的独立副本</b>；原始数据与当前工作数据都不会被改写，"
            "你在「数据清洗」页手动应用的步骤不会并入本次按钮分析。"
            + (" 疑似敏感字段不纳入自动清洗范围。" if report.sensitive_fields else "")
            + "</div>",
            unsafe_allow_html=True,
        )

        with st.form("form_guided_confirm", border=False):
            col1, col2 = st.columns(2)
            with col1:
                dup_label = st.radio(
                    "重复值策略",
                    options=list(STRATEGY_OPTIONS["duplicates"].values()),
                    key=f"guide_dup_{st.session_state.get('dataset_id')}_{need.id}",
                )
                st.caption("按全部字段判重；保留或删除只作用于分析副本。")
                missing_label = st.radio(
                    "缺失值策略",
                    options=list(STRATEGY_OPTIONS["missing"].values()),
                    key=f"guide_missing_{st.session_state.get('dataset_id')}_{need.id}",
                )
                st.caption("只处理本次涉及字段；中位数仅作用于数值字段，文本缺失保持；众数用于范围字段。")
            with col2:
                outlier_label = st.radio(
                    "异常值策略",
                    options=list(STRATEGY_OPTIONS["outliers"].values()),
                    key=f"guide_outliers_{st.session_state.get('dataset_id')}_{need.id}",
                )
                st.caption("IQR 1.5 倍边界；只处理数值字段；IQR=0 的字段不判定、不处理。")
                text_label = st.radio(
                    "文本空白策略",
                    options=list(STRATEGY_OPTIONS["text"].values()),
                    key=f"guide_text_{st.session_state.get('dataset_id')}_{need.id}",
                )
                st.caption("只清理范围字段中的文本列：去首尾空白、合并连续空白、空串转缺失。")
            submitted = st.form_submit_button(
                "确认策略并执行分析",
                type="primary",
                icon=":material/fact_check:",
                width="content",
            )
            if submitted:
                reverse = {
                    key: {label: code for code, label in STRATEGY_OPTIONS[key].items()}
                    for key in STRATEGY_OPTIONS
                }
                strategy = {
                    "duplicates": reverse["duplicates"][dup_label],
                    "missing": reverse["missing"][missing_label],
                    "outliers": reverse["outliers"][outlier_label],
                    "text": reverse["text"][text_label],
                }
                try:
                    with st.spinner("正在按确认的策略生成结果…"):
                        result = execute_need(raw, report, need, strategy)
                except Exception as exc:  # 错误要显示，不假装成功
                    st.error(f"执行失败：{exc}")
                else:
                    st.session_state.guided_result = result
                    st.session_state.need_stage = "done"
                    st.session_state.flash = (
                        "success",
                        f"已完成【{need.id}】{need.need}；原始数据未修改，详见下方结果。",
                    )
                    st.rerun()
        st.button(
            "取消并重新选择",
            key="need_cancel_btn",
            icon=":material/close:",
            width="content",
            on_click=_clear_need_cb,
        )


def _decisions_frame(decisions: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"序号": index, "清洗变更说明": text} for index, text in enumerate(decisions, start=1)]
    )


def _render_guided_result(briefing: Briefing, result: GuidedResult) -> None:
    need = result.need
    report = briefing.report
    raw: pd.DataFrame | None = st.session_state.get("raw")
    st.success(
        f"已按你确认的策略完成【{need.id}】{need.need}；分析在独立副本上执行，原始数据快照未被修改。"
    )
    st.markdown('<div class="tf-guide-heading">处理结果</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="tf-guide-restate">'
        f'<div class="tf-guide-row"><b>场景</b><span>{html.escape(need.scene)}</span></div>'
        f'<div class="tf-guide-row"><b>需求</b><span>{html.escape(need.need)}</span></div>'
        f'<div class="tf-guide-row"><b>预期输出</b><span>{html.escape(need.output)}</span></div>'
        f'<div class="tf-guide-row"><b>输出口径</b><span>{html.escape(need.caliber)}</span></div>'
        f'<div class="tf-guide-row"><b>首轮报告</b><span>{result.before_rows:,} 行 × {raw.shape[1] if raw is not None else report.file.columns} 列；'
        f'问题 / 提示 {len(report.issues)} 项；清洗后分析副本 {result.after_rows:,} 行。</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    decisions_html = "".join(f"<li>{html.escape(text)}</li>" for text in result.decisions)
    st.markdown('<div class="tf-result-section-label">预处理与清洗变更说明</div>', unsafe_allow_html=True)
    st.markdown(f'<ul class="tf-result-list">{decisions_html}</ul>', unsafe_allow_html=True)

    if result.tables:
        for table in result.tables:
            _sub_title(table.title)
            st.dataframe(
                table.frame,
                width="stretch",
                hide_index=True,
                height=min(620, 44 + 35 * max(1, len(table.frame))),
            )
            if table.caption:
                st.caption(table.caption)
    else:
        st.info("本次需求的主要输出是下方「问题清单（清洗后）」。")

    _sub_title("问题清单（清洗后分析副本）")
    if result.issues.empty:
        st.success("按当前策略处理后，未发现剩余的数据质量问题。")
    else:
        st.dataframe(
            result.issues,
            width="stretch",
            hide_index=True,
            height=min(560, 44 + 35 * len(result.issues)),
        )
    st.caption("本表为应用你确认的清洗策略后重新检查的剩余问题；清洗前的完整问题见首轮预处理报告。")

    assumptions_html = "".join(f"<li>{html.escape(text)}</li>" for text in result.assumptions)
    st.markdown('<div class="tf-result-section-label">假设与需确认项</div>', unsafe_allow_html=True)
    st.markdown(f'<ul class="tf-result-list">{assumptions_html}</ul>', unsafe_allow_html=True)

    st.markdown('<div class="tf-result-section-label">可复现操作步骤（Excel 公式 / 数据透视 / 筛选条件 / 图表类型）</div>', unsafe_allow_html=True)
    st.markdown("\n".join(f"- {step}" for step in result.steps))

    # 本次结果工作簿：保留原始数据对照、清洗后分析副本、结果表、问题清单与清洗变更
    if raw is not None:
        sheets: dict[str, pd.DataFrame] = {
            "原始数据": raw,
            "分析副本": result.cleaned_df,
        }
        for table in result.tables:
            sheets[table.title] = table.frame
        sheets["问题清单"] = result.issues
        sheets["清洗变更"] = _decisions_frame(result.decisions)
        too_large = any(len(frame) > EXCEL_ROW_LIMIT for frame in sheets.values())
    else:
        sheets = {}
        too_large = True
    st.markdown('<div class="tf-result-section-label">下载本次结果</div>', unsafe_allow_html=True)
    if raw is not None and report.sensitive_fields:
        st.markdown(
            '<div class="tf-privacy-inline"><b>隐私提示：</b>本次工作簿包含原始数据与分析副本，含疑似敏感字段 '
            + "、".join(f"「{html.escape(name)}」" for name in report.sensitive_fields)
            + "；请先在安全环境中脱敏，再分享或外发。</div>",
            unsafe_allow_html=True,
        )
    if raw is None:
        st.info("原始数据快照不可用，无法生成结果工作簿。")
    elif too_large:
        st.warning("结果工作簿中有工作表超过 Excel 导出上限 50,000 行，已禁用 Excel 下载；结果表仍可在上方查看。")
    else:
        workbook = _excel_export(sheets)
        st.download_button(
            "下载本次结果（Excel）",
            data=workbook,
            file_name=f"{_safe_stem(str(st.session_state.get('filename') or 'tableflow'))}_需求结果.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/download:",
            width="content",
            key=f"dl_guided_{need.id}",
            on_click="ignore",
        )
        st.caption("工作簿包含：原始数据、分析副本、本次结果表、清洗后问题清单、清洗变更记录。")
    st.caption("结果仅保存在当前会话内存中；刷新或关闭页面会清空。切换需求或重新确认策略可生成新的结果。")

    button_col1, button_col2, _ = st.columns([1.1, 1.0, 2.4])
    with button_col1:
        st.button(
            "重新确认清洗策略",
            key="need_restart_btn",
            width="stretch",
            on_click=_restart_need_cb,
        )
    with button_col2:
        st.button(
            "更换需求",
            key="need_clear_btn",
            width="stretch",
            on_click=_clear_need_cb,
        )


def _render_selection_guidance(briefing: Briefing) -> None:
    _section_header(
        "5 · 请选择",
        "请点击上方任一按钮（等同于回复按钮编号），或复制提示词，或补充目标。若需清洗，下一步会先确认缺失值 / 异常值 / 重复值 / 文本策略。",
    )
    questions_html = "".join(f"<li>{html.escape(question)}</li>" for question in briefing.questions)
    st.markdown(
        '<div class="tf-guide-note">为把结果做准，请先确认以下信息（1-3 个澄清问题）；未确认的假设不会写成既定事实。</div>'
        f'<ol class="tf-question-list">{questions_html}</ol>',
        unsafe_allow_html=True,
    )

    selected = _find_need(briefing, st.session_state.get("selected_need_id"))
    if selected is None:
        st.info("尚未选择需求，也没有执行任何处理。点击上方按钮、按编号选择，或补充目标后继续。")
        return
    stage = st.session_state.get("need_stage")
    if stage == "confirm":
        _render_guided_confirm(briefing, selected)
    elif stage == "done":
        result: GuidedResult | None = st.session_state.get("guided_result")
        if result is None or result.need.id != selected.id:
            st.warning("上一次结果已失效，请重新确认清洗策略。")
            return
        _render_guided_result(briefing, result)
    else:
        st.session_state.need_stage = "confirm"
        st.rerun()


def render_briefing() -> None:
    briefing = _ensure_briefing()
    if briefing is None:
        st.info("请先上传表格或载入示例数据。")
        return
    _section_header(
        "上传后的首轮分析",
        "先识别、先报告、先给选项；首轮不会自动清洗或覆盖原始数据。以下 5 部分构成本次上传的首轮报告。",
    )
    st.markdown(
        f'<div class="tf-file-strip">'
        f'<span class="tf-tag tf-tag-mint">① 文件识别</span>'
        f'<span class="tf-tag tf-tag-sky">② 预处理报告</span>'
        f'<span class="tf-tag tf-tag-lav">③ 场景匹配</span>'
        f'<span class="tf-tag tf-tag-lemon">④ 可选需求</span>'
        f'<span class="tf-tag tf-tag-purple">⑤ 请选择</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    _render_file_summary(briefing)
    _render_preprocess_report(briefing)
    _render_scene_matching(briefing)
    _render_needs(briefing)
    _render_selection_guidance(briefing)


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

    st.markdown(_quality_card_html(quality_notes(df, overview)), unsafe_allow_html=True)

    briefing = _ensure_briefing()
    sensitive_fields = briefing.report.sensitive_fields if briefing is not None else []
    overview_display = overview.copy()
    if sensitive_fields and briefing is not None:
        masked_samples = {
            profile.name: profile.sample for profile in briefing.report.fields if profile.sensitive
        }
        overview_display["示例值"] = [
            masked_samples.get(str(field), sample)
            for field, sample in zip(overview_display["字段"], overview_display["示例值"])
        ]
        st.markdown(
            '<div class="tf-privacy-inline"><b>隐私提示：</b>疑似敏感字段 '
            + "、".join(f"「{html.escape(name)}」" for name in sensitive_fields)
            + " 在字段示例与下方数据预览中已脱敏；统计、图表与导出仍使用完整值，异地分享前请先确认。</div>",
            unsafe_allow_html=True,
        )

    _section_header("字段概览", "每个字段的类型、完整度、唯一值数量和示例值一目了然。")
    st.dataframe(
        overview_display,
        width="stretch",
        hide_index=True,
        height=min(480, 44 + 35 * len(overview_display)),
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
    if sensitive_fields:
        preview = mask_sensitive_frame(preview, sensitive_fields)
    st.dataframe(preview, width="stretch", hide_index=True, height=400)
    if total_rows > PREVIEW_ROWS:
        st.caption(
            f"仅预览前 {PREVIEW_ROWS:,} 行，共 {total_rows:,} 行；统计、图表与导出始终基于完整数据。"
            + ("疑似敏感字段已脱敏显示。" if sensitive_fields else "")
        )
    else:
        st.caption(
            f"共 {total_rows:,} 行 × {df.shape[1]} 列。可点击表格右上角的全屏按钮查看完整数据。"
            + ("疑似敏感字段已脱敏显示。" if sensitive_fields else "")
        )


# ---------------------------------------------------------------------------
# Tab 2：数据清洗
# ---------------------------------------------------------------------------


def render_cleaning(df: pd.DataFrame, version: int) -> None:
    _section_header(
        "数据清洗",
        "先预览规则与结果，再由你确认应用；每一步只作用在当前工作数据上并加入撤销栈，原始数据始终保留。",
    )
    pending = st.session_state.get("pending_clean")
    if pending:
        with st.container(border=True):
            st.markdown('<div class="tf-pending-title">待确认的清洗方案</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="tf-pending-rule"><b>规则与变更：</b>{html.escape(str(pending.get("rule") or ""))}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="tf-pending-meta">'
                f'<span class="tf-tag tf-tag-lemon">行数 {int(pending.get("before_rows", 0)):,} → {len(pending.get("df")):,}</span>'
                f'<span class="tf-tag tf-tag-sky">列数 {int(pending.get("before_cols", 0))} → {pending.get("df").shape[1]}</span>'
                '<span class="tf-tag tf-tag-pink">尚未应用</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.caption("确认前不会改动当前工作数据；取消后维持原样。确认后可在上方撤销。")
            preview = pending.get("df")
            if isinstance(preview, pd.DataFrame):
                preview = preview.head(8).copy()
                briefing = _ensure_briefing()
                if briefing is not None and briefing.report.sensitive_fields:
                    preview = mask_sensitive_frame(preview, briefing.report.sensitive_fields)
                st.dataframe(preview, width="stretch", hide_index=True, height=min(360, 44 + 35 * max(1, len(preview))))
                st.caption("仅预览前 8 行；敏感字段已脱敏。")
            confirm_col, cancel_col, _ = st.columns([1.0, 1.0, 2.4])
            with confirm_col:
                st.button(
                    "确认并应用",
                    key="clean_confirm_apply",
                    type="primary",
                    icon=":material/check_circle:",
                    width="stretch",
                    on_click=_confirm_pending_cb,
                )
            with cancel_col:
                st.button(
                    "取消方案",
                    key="clean_confirm_cancel",
                    icon=":material/close:",
                    width="stretch",
                    on_click=_cancel_pending_cb,
                )
            st.caption("如需调整，可继续在下方生成新方案（新方案会替换当前待确认方案）；也可以先取消再操作。")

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

    missing_tag = (
        f'<span class="tf-tag tf-tag-lemon">缺失 {total_missing:,} 格</span>'
        if total_missing
        else '<span class="tf-tag tf-tag-mint">无缺失</span>'
    )
    duplicate_tag = (
        f'<span class="tf-tag tf-tag-pink">重复 {duplicate_count:,} 行</span>'
        if duplicate_count
        else '<span class="tf-tag tf-tag-mint">无重复</span>'
    )
    st.markdown(
        '<div class="tf-status-strip tf-tags-row">'
        + missing_tag
        + duplicate_tag
        + f'<span class="tf-tag tf-tag-sky">{len(text_fields)} 个文本字段</span>'
        + f'<span class="tf-tag tf-tag-lav">{len(numeric_fields)} 个数值字段</span>'
        + "</div>",
        unsafe_allow_html=True,
    )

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
            submitted = st.form_submit_button("生成缺失值处理方案", type="primary", icon=":material/cleaning_services:", width="content")
            if submitted:
                strategy = FILL_LABELS[strategy_label]
                if strategy == "drop":
                    _run_clean(lambda: drop_missing_rows(df, cols), title="缺失值处理")
                else:
                    _run_clean(
                        lambda: fill_missing(df, cols, strategy, constant_value if strategy == "constant" else None),
                        title="缺失值处理",
                    )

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
            submitted = st.form_submit_button("生成去重方案", type="primary", icon=":material/filter_alt:", width="content")
            if submitted:
                _run_clean(
                    lambda: drop_duplicates(df, subset, "first" if keep_label.startswith("保留首次") else "last"),
                    title="重复值处理",
                )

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
                submitted = st.form_submit_button("生成文本清理方案", type="primary", icon=":material/format_clear:", width="content")
                if submitted:
                    _run_clean(lambda: clean_text_columns(df, text_selected), title="文本清理")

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
            submitted = st.form_submit_button("生成类型转换方案", type="primary", icon=":material/sync_alt:", width="content")
            if submitted:
                _run_clean(
                    lambda: convert_column_types(df, convert_cols, TYPE_LABELS_UI[target_label]),
                    title="类型转换",
                )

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
                submitted = st.form_submit_button("生成重命名方案", type="primary", icon=":material/edit:", width="content")
                if submitted:
                    _run_clean(lambda: rename_column(df, old_name, new_name), title="重命名字段")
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
                submitted = st.form_submit_button("生成删列方案", type="primary", icon=":material/delete:", width="content")
                if submitted:
                    _run_clean(lambda: drop_columns(df, drop_selected), title="删除字段")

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
                submitted = st.form_submit_button("生成计算列方案", type="primary", icon=":material/calculate:", width="content")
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
                        ),
                        title="计算列",
                    )

    log_frame = _clean_log_frame()
    if not log_frame.empty:
        with st.expander(f"清洗变更记录 · {len(log_frame)} 步（可撤销 / 可恢复原始数据）", expanded=True):
            st.dataframe(log_frame, width="stretch", hide_index=True, height=min(360, 44 + 35 * len(log_frame)))
            st.caption("每一步都会记录规则与行列变化；撤销上一步会同步移除最后一条记录，恢复原始数据会清空全部记录。")
            st.download_button(
                "下载清洗变更记录 CSV",
                data=_csv_export(log_frame),
                file_name="清洗变更记录.csv",
                mime="text/csv",
                icon=":material/download:",
                width="content",
                key="dl_clean_log_csv",
                on_click="ignore",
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
    raw_rows = len(raw) if raw is not None else 0
    excel_disabled = max(row_count, raw_rows) > EXCEL_ROW_LIMIT
    briefing = _ensure_briefing()
    report = briefing.report if briefing is not None else None
    log_frame = _clean_log_frame()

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
    kpi2.metric("清洗步骤", f"{len(st.session_state.get('clean_log') or [])} 步", border=True)
    kpi3.metric("Excel 导出上限", f"{EXCEL_ROW_LIMIT:,} 行", border=True)

    if excel_disabled:
        largest = max(row_count, raw_rows)
        st.warning(
            f"当前数据或原始快照有 {largest:,} 行，超过 Excel 工作簿导出上限 {EXCEL_ROW_LIMIT:,} 行。"
            "CSV 导出不受影响；如需 Excel，请先在「数据清洗」中减少数据量，或改用 CSV。"
        )
    if report is not None and report.sensitive_fields:
        st.markdown(
            '<div class="tf-privacy-inline"><b>隐私提示：</b>原始数据 / 当前数据包含疑似敏感字段 '
            + "、".join(f"「{html.escape(name)}」" for name in report.sensitive_fields)
            + "；首轮样例已脱敏，但导出的工作簿保存的是完整数据，对外传播前请先脱敏。</div>",
            unsafe_allow_html=True,
        )

    csv_data = _csv_export(df)
    excel_current_data = _excel_export({"当前数据": df}) if not excel_disabled else b""
    workbook_data = b""
    if not excel_disabled:
        sheets: dict[str, pd.DataFrame] = {
            "原始数据": raw if raw is not None else df,
            "当前数据": df,
            "字段概览": overview,
            "清洗记录": log_frame,
        }
        if report is not None:
            sheets["问题清单"] = issue_frame(report.issues)
            sheets["预处理报告"] = sections_frame(report.sections)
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
            st.caption("原始数据 + 当前数据 + 字段概览 + 清洗记录 + 首轮问题清单 / 预处理报告 + 汇总统计；已生成的分组汇总、归类频次也会一并写入。")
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

    all_sheets = [
        "原始数据", "当前数据", "字段概览", "清洗记录", "问题清单", "预处理报告",
        "汇总统计", "分组汇总", "分类频次",
    ]
    included = ["原始数据", "当前数据", "字段概览", "清洗记录"]
    if report is not None:
        included.extend(["问题清单", "预处理报告"])
    if summary is not None:
        included.append("汇总统计")
    if group_display is not None:
        included.append("分组汇总")
    if freq_display is not None:
        included.append("分类频次")
    missing_sheets = [name for name in all_sheets if name not in included]
    sheet_tags = "".join(f'<span class="tf-tag tf-tag-mint">✓ {html.escape(name)}</span>' for name in included)
    sheet_tags += "".join(
        f'<span class="tf-tag tf-tag-neutral">未生成 · {html.escape(name)}</span>' for name in missing_sheets
    )
    st.markdown(
        '<div class="tf-export-note">'
        "<div><b>本次「完整分析工作簿」包含情况</b>：绿色标签为已包含，灰色标签为尚未生成。</div>"
        f'<div class="tf-tags-row">{sheet_tags}</div>'
        "清洗记录为确认应用的手动清洗步骤；问题清单与预处理报告来自首轮分析（原始快照）。"
        "分组汇总与分类频次来自「分组统计」页最近一次生成的结果；如果希望包含它们，请先到该页确认字段与指标。"
        "统计汇总默认包含全部数值字段的核心指标；Excel 工作表自动设置表头样式、冻结首行、筛选与列宽。"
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
        if label == TAB_BRIEF:
            render_briefing()
        elif label == TAB_OVERVIEW:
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
