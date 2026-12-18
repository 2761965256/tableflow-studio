"""文件解析、基础校验与导出。

这里只放不依赖 Streamlit 的纯函数，方便单元测试和复用。
"""

from __future__ import annotations

import codecs
import csv
import io
import re
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

# 单个数据集最多处理的行数（保护浏览器会话与 Streamlit Community Cloud 内存）
MAX_ROWS = 100_000
# Excel 文件写出上限（写 xlsx 比 CSV 昂贵得多）
EXCEL_ROW_LIMIT = 50_000
SUPPORTED_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx"}

_UNNAMED_RE = re.compile(r"^Unnamed:\s*\d+(?:\.\d+)?$")
_ILLEGAL_XLSX_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_SHEET_NAME_INVALID = re.compile(r"[\[\]:*?/\\]")


class TableParseError(ValueError):
    """文件无法被解析为可用的数据表。"""


# ---------------------------------------------------------------------------
# 读取与解析
# ---------------------------------------------------------------------------


def detect_text_encoding(data: bytes) -> str:
    """探测文本编码，返回实际用于解码的编码名。"""
    if not data:
        raise TableParseError("文件内容为空。")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        candidates = ("utf-16", "utf-8-sig")
    else:
        candidates = ("utf-8-sig", "utf-8", "gb18030", "big5", "latin-1")
    for encoding in candidates:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" in text:
            raise TableParseError("文件似乎不是纯文本，请确认上传的是 CSV/TSV/TXT 或 XLSX 文件。")
        return encoding
    raise TableParseError("无法识别文本编码，请将文件另存为 UTF-8 后重试。")


def decode_text(data: bytes) -> str:
    """按常见中文环境编码依次尝试解码文本。"""
    encoding = detect_text_encoding(data)
    try:
        return data.decode(encoding)
    except UnicodeDecodeError as exc:  # pragma: no cover - detect_text_encoding 已先验证
        raise TableParseError("无法识别文本编码，请将文件另存为 UTF-8 后重试。") from exc


def detect_delimiter(text: str, suffix: str = ".csv") -> str:
    """探测文本表格的分隔符；探测失败时回退到出现次数最多的候选符号。"""
    if suffix == ".tsv":
        return "\t"
    sample = "\n".join(text.splitlines()[:30])[:16384]
    if not sample.strip():
        return ","
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        first_line = next((line for line in text.splitlines() if line.strip()), "")
        counts = {delimiter: first_line.count(delimiter) for delimiter in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def normalize_columns(columns: Any) -> list[str]:
    """规范化列名：去首尾空白、合并连续空白、补全无名列并消除重名。"""
    normalized: list[str] = []
    seen: set[str] = set()
    for index, column in enumerate(columns):
        name = re.sub(r"\s+", " ", str(column)).strip()
        if not name or _UNNAMED_RE.match(name):
            name = f"未命名列_{index + 1}"
        base = name
        suffix = 2
        while name in seen:
            name = f"{base}_{suffix}"
            suffix += 1
        seen.add(name)
        normalized.append(name)
    return normalized


def _sanitize_frame(df: pd.DataFrame, label: str, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    """移除全空行列、规范列名并校验行数上限。"""
    if not isinstance(df, pd.DataFrame):
        raise TableParseError(f"{label}不是有效的数据表。")
    frame = df.copy()
    frame = frame.dropna(axis=1, how="all").dropna(how="all")
    if frame.shape[1] == 0 or frame.empty:
        raise TableParseError(f"{label}中没有可用的数据行，请检查文件内容后重试。")
    if len(frame) > max_rows:
        raise TableParseError(
            f"{label}实际数据为 {len(frame):,} 行，超过当前上限 {max_rows:,} 行。请拆分文件或先抽样后再上传。"
        )
    frame.columns = normalize_columns(frame.columns)
    return frame.reset_index(drop=True)


def _read_delimited(data: bytes, suffix: str, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    text = decode_text(data)
    if not text.strip():
        raise TableParseError("文件内容为空。")
    separator = detect_delimiter(text, suffix)
    try:
        frame = pd.read_csv(io.StringIO(text), sep=separator, nrows=max_rows + 1)
    except pd.errors.EmptyDataError as exc:
        raise TableParseError("文件中没有可读取的表头或数据。") from exc
    except (pd.errors.ParserError, ValueError, UnicodeError) as exc:
        raise TableParseError(f"文本解析失败，请检查分隔符、引号是否成对：{exc}") from exc
    if frame.shape[1] == 1 and separator != "," and text.count(",") > text.count(separator):
        # 极少数单列文本会被误判成包含标点的分隔符，交给更稳健的逗号重试。
        try:
            retry = pd.read_csv(io.StringIO(text), sep=",", nrows=max_rows + 1)
        except (pd.errors.ParserError, ValueError, pd.errors.EmptyDataError):
            retry = frame
        if retry.shape[1] > frame.shape[1]:
            frame = retry
    return _sanitize_frame(frame, "上传的文本文件", max_rows=max_rows)


def _read_excel(data: bytes, max_rows: int = MAX_ROWS) -> dict[str, pd.DataFrame]:
    try:
        workbook = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
    except Exception as exc:  # openpyxl 对损坏/加密文件会抛出多种异常
        raise TableParseError("无法打开 Excel 文件，请确认它是未加密的 .xlsx 文件。") from exc

    sheets: dict[str, pd.DataFrame] = {}
    with workbook:
        for sheet_name in workbook.sheet_names:
            try:
                raw = workbook.parse(sheet_name=sheet_name)
            except Exception as exc:
                raise TableParseError(f"读取工作表「{sheet_name}」失败：{exc}") from exc
            raw = raw.dropna(axis=1, how="all").dropna(how="all")
            if raw.empty or raw.shape[1] == 0:
                continue
            sheets[sheet_name] = _sanitize_frame(raw, f"工作表「{sheet_name}」", max_rows=max_rows)
    if not sheets:
        raise TableParseError("Excel 文件中没有找到包含数据的工作表。")
    return sheets


def parse_table_bytes(data: bytes, filename: str, *, max_rows: int = MAX_ROWS) -> dict[str, pd.DataFrame]:
    """把上传的字节解析为 ``{工作表名: DataFrame}``。

    文本文件固定返回一个名为“数据”的工作表；Excel 保留真实的工作表名（跳过空表）。
    """
    if not data:
        raise TableParseError("文件内容为空。")
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise TableParseError("仅支持 CSV、TSV、TXT 和 XLSX 文件，请重新选择。")
    if suffix == ".xlsx":
        return _read_excel(data, max_rows=max_rows)
    return {"数据": _read_delimited(data, suffix, max_rows=max_rows)}


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """写出带 BOM 的 UTF-8 CSV，Excel 双击打开中文不乱码。"""
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def _make_sheet_name(name: str, used: set[str]) -> str:
    cleaned = _SHEET_NAME_INVALID.sub("_", str(name)).strip().strip("'")
    cleaned = cleaned[:31] if cleaned else "Sheet"
    if cleaned not in used:
        used.add(cleaned)
        return cleaned
    base = cleaned[:28]
    index = 2
    while f"{base}_{index}" in used:
        index += 1
    unique = f"{base}_{index}"
    used.add(unique)
    return unique


def _excel_safe_frame(df: pd.DataFrame) -> pd.DataFrame:
    """处理 Excel 不支持的内容：时区、非法控制字符与列名。"""
    frame = df.copy()
    frame.columns = [_ILLEGAL_XLSX_CHARS.sub("", str(col)) for col in frame.columns]
    for column in frame.columns:
        series = frame[column]
        if isinstance(series.dtype, pd.DatetimeTZDtype):
            frame[column] = series.dt.tz_localize(None)
        elif ptypes.is_object_dtype(series.dtype) or ptypes.is_string_dtype(series.dtype):
            frame[column] = series.map(
                lambda value: _ILLEGAL_XLSX_CHARS.sub("", value) if isinstance(value, str) else value
            )
    return frame


def _style_worksheet(worksheet: Any, frame: pd.DataFrame) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    worksheet.freeze_panes = "A2"
    worksheet.sheet_view.showGridLines = False
    if worksheet.max_row >= 1:
        header_fill = PatternFill("solid", fgColor="4F46E5")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        worksheet.row_dimensions[1].height = 24
    if worksheet.max_row >= 2 and worksheet.max_column >= 1:
        worksheet.auto_filter.ref = worksheet.dimensions
    for index, column in enumerate(frame.columns, start=1):
        sample = [len(str(column))]
        if len(frame) > 0:
            sample.extend(frame[column].iloc[:200].astype(str).str.len().tolist())
        width = max(10.0, min(38.0, max(sample) * 1.45 + 2))
        worksheet.column_dimensions[get_column_letter(index)].width = width


def dataframes_to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """把多个 DataFrame 写成一个带样式的多工作表 Excel 文件。"""
    if not sheets:
        raise ValueError("没有可导出的工作表。")
    for name, frame in sheets.items():
        if len(frame) > EXCEL_ROW_LIMIT:
            raise ValueError(
                f"工作表「{name}」有 {len(frame):,} 行，超过 Excel 导出上限 {EXCEL_ROW_LIMIT:,} 行，请改用 CSV 导出。"
            )

    buffer = io.BytesIO()
    used_names: set[str] = set()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for raw_name, frame in sheets.items():
            sheet_name = _make_sheet_name(raw_name, used_names)
            safe_frame = _excel_safe_frame(frame)
            safe_frame.to_excel(writer, sheet_name=sheet_name, index=False)
            _style_worksheet(writer.sheets[sheet_name], safe_frame)
    return buffer.getvalue()
