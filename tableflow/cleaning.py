"""数据清洗与派生列。

所有函数接收 DataFrame，返回 ``CleanResult``（不修改入参），
由界面层决定是否提交到撤销栈。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

TYPE_LABELS = {"float": "小数", "int": "整数", "text": "文本", "datetime": "日期"}
OPERATOR_SYMBOLS = {"add": "+", "sub": "-", "mul": "×", "div": "÷"}
OPERATORS = tuple(OPERATOR_SYMBOLS)
FILL_STRATEGIES = ("mean", "median", "mode", "constant")


@dataclass
class CleanResult:
    """一次清洗操作的结果。"""

    df: pd.DataFrame
    changed: bool
    message: str


def _unchanged(df: pd.DataFrame, message: str) -> CleanResult:
    return CleanResult(df=df.copy(deep=True), changed=False, message=message)


def _changed(df: pd.DataFrame, message: str) -> CleanResult:
    return CleanResult(df=df, changed=True, message=message)


def _require_columns(df: pd.DataFrame, columns: list[str] | tuple[str, ...], what: str = "字段") -> list[str]:
    selected = list(dict.fromkeys(columns or []))
    if not selected:
        raise ValueError(f"请至少选择一个{what}。")
    missing = [column for column in selected if column not in df.columns]
    if missing:
        raise ValueError(f"{what}不存在：{', '.join(map(str, missing))}。")
    return selected


def _brief(columns: list[str] | tuple[str, ...], limit: int = 3) -> str:
    columns = list(columns)
    if len(columns) <= limit:
        return "、".join(f"「{column}」" for column in columns)
    return "、".join(f"「{column}」" for column in columns[:limit]) + f" 等 {len(columns)} 个字段"


def _is_numeric(series: pd.Series) -> bool:
    return bool(ptypes.is_numeric_dtype(series.dtype) and not ptypes.is_bool_dtype(series.dtype))


def _is_text_like(series: pd.Series) -> bool:
    return not (
        _is_numeric(series)
        or ptypes.is_bool_dtype(series.dtype)
        or ptypes.is_datetime64_any_dtype(series.dtype)
    )


# ---------------------------------------------------------------------------
# 缺失值
# ---------------------------------------------------------------------------


def drop_missing_rows(df: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> CleanResult:
    """删除在所选字段中任意一个为空的整行。"""
    selected = _require_columns(df, columns)
    before = len(df)
    result = df.dropna(subset=selected).reset_index(drop=True)
    removed = before - len(result)
    if removed == 0:
        return _unchanged(df, f"{_brief(selected)}没有缺失值，未删除任何行。")
    return _changed(result, f"已删除 {removed} 行在{_brief(selected)}中存在缺失值的数据。")


def fill_missing(
    df: pd.DataFrame,
    columns: list[str] | tuple[str, ...],
    strategy: str,
    constant: Any = None,
) -> CleanResult:
    """按均值 / 中位数 / 众数 / 常量填充缺失值。"""
    selected = _require_columns(df, columns)
    if strategy not in FILL_STRATEGIES:
        raise ValueError(f"不支持的填充方式：{strategy}。")

    before = int(df[selected].isna().sum().sum())
    if before == 0:
        return _unchanged(df, f"{_brief(selected)}没有缺失值，无需填充。")

    frame = df.copy()
    skipped: list[str] = []

    if strategy in {"mean", "median"}:
        numeric_columns = [column for column in selected if _is_numeric(frame[column])]
        if not numeric_columns:
            raise ValueError("均值 / 中位数填充只支持数值字段，请选择数值列或改用众数 / 常量填充。")
        ignored = [column for column in selected if column not in numeric_columns]
        if ignored:
            skipped.extend(ignored)
        for column in numeric_columns:
            series = frame[column]
            value = series.mean() if strategy == "mean" else series.median()
            if pd.isna(value):
                skipped.append(column)
                continue
            frame[column] = series.fillna(value)
        after = int(frame[selected].isna().sum().sum())
        filled = before - after
        if filled == 0:
            return _unchanged(df, "所选数值字段全部为空，无法计算均值 / 中位数，数据未修改。")
        label = "均值" if strategy == "mean" else "中位数"
        message = f"已使用{label}填充 {filled} 个缺失单元格（{len(numeric_columns)} 个数值字段）。"
        if skipped:
            message = message[:-1] + f"，{len(skipped)} 个字段无法填充或不是数值列，已保留原状。"
        return _changed(frame, message)

    if strategy == "mode":
        for column in selected:
            series = frame[column]
            modes = series.mode(dropna=True)
            if modes.empty:
                skipped.append(column)
                continue
            frame[column] = series.fillna(modes.iloc[0])
        after = int(frame[selected].isna().sum().sum())
        filled = before - after
        if filled == 0:
            return _unchanged(df, "所选字段全部为空，无法计算众数，数据未修改。")
        message = f"已使用众数填充 {filled} 个缺失单元格。"
        if skipped:
            message = message[:-1] + f"，{_brief(skipped)} 全部为空，未填充。"
        return _changed(frame, message)

    # constant
    if constant is None or (isinstance(constant, str) and constant.strip() == ""):
        raise ValueError("常量填充值不能为空。")
    constant_text = str(constant).strip()
    numeric_constant = pd.to_numeric(pd.Series([constant_text]), errors="coerce").iloc[0]
    numeric_columns = [column for column in selected if _is_numeric(frame[column])]
    text_columns = [column for column in selected if column not in numeric_columns]
    if numeric_columns and pd.isna(numeric_constant):
        raise ValueError("所选字段中包含数值列，常量填充值必须是数字；请改用数值，或只选择文本字段。")
    for column in numeric_columns:
        frame[column] = frame[column].fillna(numeric_constant)
    for column in text_columns:
        frame[column] = frame[column].fillna(constant_text)
    after = int(frame[selected].isna().sum().sum())
    filled = before - after
    if filled == 0:
        return _unchanged(df, "没有可填充的缺失单元格，数据未修改。")
    return _changed(frame, f"已使用常量「{constant_text[:20]}」填充 {filled} 个缺失单元格。")


# ---------------------------------------------------------------------------
# 重复值
# ---------------------------------------------------------------------------


def drop_duplicates(
    df: pd.DataFrame,
    subset: list[str] | tuple[str, ...] | None = None,
    keep: str = "first",
) -> CleanResult:
    """删除重复行；``subset`` 为空表示按全部字段判重。"""
    if keep not in {"first", "last"}:
        raise ValueError("keep 只能是 'first' 或 'last'。")
    fields = list(dict.fromkeys(subset or []))
    if fields:
        _require_columns(df, fields)
        scope = "按" + _brief(fields)
    else:
        fields = list(df.columns)
        scope = "按全部字段"
    mask = df.duplicated(subset=fields, keep=keep)
    removed = int(mask.sum())
    if removed == 0:
        return _unchanged(df, "没有发现重复行，数据未修改。")
    result = df.loc[~mask].reset_index(drop=True)
    kept_text = "首次" if keep == "first" else "末次"
    return _changed(result, f"已{scope}删除 {removed} 行重复数据（保留{kept_text}出现的记录）。")


# ---------------------------------------------------------------------------
# 文本与类型
# ---------------------------------------------------------------------------


def _non_null_strings(series: pd.Series) -> pd.Series:
    mask = series.notna()
    return series[mask].astype(str).reset_index(drop=True)


def _values_differ(left: pd.Series, right: pd.Series) -> bool:
    if not left.isna().equals(right.isna()):
        return True
    return not _non_null_strings(left).equals(_non_null_strings(right))


def clean_text_columns(df: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> CleanResult:
    """清理文本列：合并连续空白、去除首尾空格，并把空字符串转为缺失值。"""
    selected = _require_columns(df, columns)
    non_text = [column for column in selected if not _is_text_like(df[column])]
    if non_text:
        raise ValueError(
            f"文本清理只适用于文本字段，{_brief(non_text)}不是文本类型；如需清洗日期或数字请先转换类型。"
        )
    frame = df.copy()
    changed_columns: list[str] = []
    for column in selected:
        cleaned = frame[column].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
        cleaned = cleaned.mask(cleaned == "", pd.NA)
        if _values_differ(frame[column], cleaned):
            changed_columns.append(column)
        frame[column] = cleaned
    if not changed_columns:
        return _unchanged(df, "所选文本字段没有多余空白或空字符串，无需清理。")
    return _changed(
        frame,
        f"已清理 {_brief(changed_columns)}：去除首尾空格与连续空白，并将空字符串转为缺失值。",
    )


def convert_column_types(df: pd.DataFrame, columns: list[str] | tuple[str, ...], target: str) -> CleanResult:
    """转换字段类型；无法解析的非空值会在提示后置为缺失。"""
    selected = _require_columns(df, columns)
    if target not in TYPE_LABELS:
        raise ValueError(f"不支持的目标类型：{target}。")
    label = TYPE_LABELS[target]

    frame = df.copy()
    invalid_total = 0
    effective_columns: list[str] = []
    for column in selected:
        original = frame[column]
        if target == "float":
            converted = pd.to_numeric(original, errors="coerce").astype("float64")
            invalid = int((original.notna() & converted.isna()).sum())
        elif target == "int":
            numeric = pd.to_numeric(original, errors="coerce")
            non_null = numeric.dropna()
            if len(non_null) and bool((non_null % 1 != 0).any()):
                raise ValueError(
                    f"字段「{column}」包含非整数值，无法无损转换为整数；请改选小数类型，或先创建四舍五入后的计算列。"
                )
            converted = numeric.astype("Int64")
            invalid = int((original.notna() & converted.isna()).sum())
        elif target == "datetime":
            if ptypes.is_datetime64_any_dtype(original.dtype):
                converted = original.copy()
            else:
                try:
                    converted = pd.to_datetime(original, errors="coerce", format="mixed")
                except (ValueError, TypeError):
                    converted = pd.to_datetime(original, errors="coerce")
                if converted.dtype == object:
                    converted = pd.to_datetime(converted, errors="coerce", utc=True).dt.tz_localize(None)
            invalid = int((original.notna() & converted.isna()).sum())
        else:  # text
            converted = original.astype("string")
            invalid = 0

        dtype_changed = original.dtype != converted.dtype
        values_changed = not original.equals(converted)
        if dtype_changed or values_changed:
            frame[column] = converted
            effective_columns.append(column)
        invalid_total += invalid

    if not effective_columns:
        return _unchanged(df, f"所选字段已经是{label}类型，无需转换。")
    message = f"已将 {len(effective_columns)} 个字段转换为{label}类型"
    if invalid_total:
        message += f"，其中 {invalid_total} 个无法解析的非空值被置为缺失"
    return _changed(frame, message + "。")


# ---------------------------------------------------------------------------
# 列结构
# ---------------------------------------------------------------------------


def rename_column(df: pd.DataFrame, old: str, new: str) -> CleanResult:
    """重命名单个字段。"""
    _require_columns(df, [old])
    cleaned = " ".join(str(new).split()) if new is not None else ""
    if not cleaned:
        raise ValueError("新列名不能为空。")
    if cleaned == old:
        return _unchanged(df, "列名未发生变化。")
    if cleaned in df.columns:
        raise ValueError(f"列名「{cleaned}」已存在，请换一个名称。")
    frame = df.copy()
    frame.columns = [cleaned if column == old else column for column in frame.columns]
    return _changed(frame, f"已将字段「{old}」重命名为「{cleaned}」。")


def drop_columns(df: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> CleanResult:
    """删除若干字段（至少保留一列）。"""
    selected = _require_columns(df, columns)
    remaining = [column for column in df.columns if column not in selected]
    if not remaining:
        raise ValueError("至少需要保留一列数据，不能删除全部字段。")
    result = df.drop(columns=selected)
    return _changed(result, f"已删除 {_brief(selected)}，当前保留 {len(remaining)} 个字段。")


def add_calculated_column(
    df: pd.DataFrame,
    name: str,
    left: str,
    operator: str,
    *,
    right_col: str | None = None,
    right_value: float | int | None = None,
    decimals: int | None = None,
) -> CleanResult:
    """用两个数值字段或一个数值字段与常数生成新列。"""
    _require_columns(df, [left])
    if operator not in OPERATORS:
        raise ValueError(f"不支持的运算符：{operator}。")
    cleaned_name = " ".join(str(name).split()) if name is not None else ""
    if not cleaned_name:
        raise ValueError("新计算列的名称不能为空。")
    if cleaned_name in df.columns:
        raise ValueError(f"列名「{cleaned_name}」已存在，请换一个名称。")
    if not _is_numeric(df[left]):
        raise ValueError(f"字段「{left}」不是数值类型，无法参与计算。")
    if decimals is not None and (not isinstance(decimals, int) or not 0 <= decimals <= 6):
        raise ValueError("小数位数必须是 0 到 6 之间的整数。")

    left_series = pd.to_numeric(df[left], errors="coerce").astype("float64")
    if right_col is not None:
        _require_columns(df, [right_col])
        if not _is_numeric(df[right_col]):
            raise ValueError(f"字段「{right_col}」不是数值类型，无法参与计算。")
        right_series = pd.to_numeric(df[right_col], errors="coerce").astype("float64")
        right_label = f"「{right_col}」"
    elif right_value is not None:
        parsed = pd.to_numeric(pd.Series([right_value]), errors="coerce").iloc[0]
        if pd.isna(parsed):
            raise ValueError("常数操作数必须是有效数字。")
        right_series = float(parsed)
        right_label = f"常数 {parsed}"
    else:
        raise ValueError("请提供右操作数（字段或常数）。")

    if operator == "add":
        calculated = left_series + right_series
    elif operator == "sub":
        calculated = left_series - right_series
    elif operator == "mul":
        calculated = left_series * right_series
    else:
        if isinstance(right_series, pd.Series):
            safe_right = right_series.mask(right_series == 0)
            calculated = left_series.div(safe_right)
        else:
            calculated = left_series.div(float(right_series)) if float(right_series) != 0 else pd.Series(
                float("nan"), index=df.index
            )
    if decimals is not None:
        calculated = calculated.round(decimals)

    frame = df.copy()
    frame[cleaned_name] = calculated
    symbol = OPERATOR_SYMBOLS[operator]
    message = f"已创建计算列「{cleaned_name}」=「{left}」{symbol}{right_label}"
    if operator == "div":
        message += "（除数为 0 的位置置为缺失）"
    if decimals is not None:
        message += f"，保留 {decimals} 位小数"
    return _changed(frame, message + "。")
