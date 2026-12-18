"""描述统计、分组汇总、归类统计与字段体检。"""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from pandas.api import types as ptypes

# 汇总统计指标：界面展示名 -> 计算方式
SUMMARY_METRICS: dict[str, str] = {
    "计数": "count",
    "缺失": "missing",
    "唯一值": "unique",
    "求和": "sum",
    "均值": "mean",
    "中位数": "median",
    "最小值": "min",
    "最大值": "max",
    "标准差": "std",
    "25%分位": "q25",
    "75%分位": "q75",
}
DEFAULT_SUMMARY_METRICS: list[str] = [
    "计数",
    "缺失",
    "唯一值",
    "求和",
    "均值",
    "中位数",
    "最小值",
    "最大值",
    "标准差",
]
INTEGER_METRICS = {"计数", "缺失", "唯一值"}

# 分组汇总指标
GROUP_METRICS: dict[str, str] = {
    "记录数": "size",
    "求和": "sum",
    "均值": "mean",
    "中位数": "median",
    "最小值": "min",
    "最大值": "max",
    "标准差": "std",
    "去重计数": "nunique",
}
DEFAULT_GROUP_METRICS: list[str] = ["记录数", "求和", "均值"]

_ID_LIKE_TOKENS = (
    "编号",
    "序号",
    "id",
    "代码",
    "日期",
    "时间",
    "date",
    "time",
    "姓名",
    "名称",
    "name",
    "title",
)
_MEASURE_PRIORITY = (
    "销售额",
    "销售金额",
    "金额",
    "收入",
    "营收",
    "利润",
    "gmv",
    "amount",
    "revenue",
    "sales",
    "数量",
    "销量",
    "业绩",
    "完成率",
    "评分",
    "得分",
    "满意度",
)
_MEASURE_EXCLUDE = ("编号", "序号", "id", "单价", "价格", "折扣")


# ---------------------------------------------------------------------------
# 字段分类
# ---------------------------------------------------------------------------


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """可参与数值计算的字段（排除布尔列）。"""
    return [
        str(column)
        for column in df.columns
        if ptypes.is_numeric_dtype(df[column].dtype) and not ptypes.is_bool_dtype(df[column].dtype)
    ]


def datetime_columns(df: pd.DataFrame) -> list[str]:
    return [str(column) for column in df.columns if ptypes.is_datetime64_any_dtype(df[column].dtype)]


def non_numeric_columns(df: pd.DataFrame) -> list[str]:
    numeric = set(numeric_columns(df))
    return [str(column) for column in df.columns if str(column) not in numeric]


def text_columns(df: pd.DataFrame) -> list[str]:
    """供文本清理使用的字段：非数值、非日期、非布尔。"""
    excluded = set(numeric_columns(df)) | set(datetime_columns(df)) | {
        str(column) for column in df.columns if ptypes.is_bool_dtype(df[column].dtype)
    }
    return [str(column) for column in df.columns if str(column) not in excluded]


def dtype_label(series: pd.Series) -> str:
    dtype = series.dtype
    if ptypes.is_bool_dtype(dtype):
        return "布尔"
    if ptypes.is_integer_dtype(dtype):
        return "整数"
    if ptypes.is_float_dtype(dtype):
        return "小数"
    if ptypes.is_datetime64_any_dtype(dtype):
        return "日期时间"
    if ptypes.is_string_dtype(dtype) or ptypes.is_object_dtype(dtype):
        return "文本"
    if isinstance(dtype, pd.CategoricalDtype):
        return "分类"
    return str(dtype)


def _unique_name(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    suffix = 2
    while f"{base}_{suffix}" in used:
        suffix += 1
    name = f"{base}_{suffix}"
    used.add(name)
    return name


# ---------------------------------------------------------------------------
# 字段体检
# ---------------------------------------------------------------------------


def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    """逐字段给出类型、非空数、缺失率、唯一值数与示例值。"""
    rows: list[dict[str, object]] = []
    total = len(df)
    for column in df.columns:
        series = df[column]
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        missing_rate = round(missing / total * 100, 2) if total else 0.0
        non_null_values = series.dropna()
        sample = ""
        if not non_null_values.empty:
            sample = str(non_null_values.iloc[0]).replace("\n", " ").strip()
            if len(sample) > 36:
                sample = sample[:35] + "…"
        rows.append(
            {
                "字段": str(column),
                "类型": dtype_label(series),
                "非空数": non_null,
                "缺失数": missing,
                "缺失率(%)": missing_rate,
                "唯一值数": int(series.nunique(dropna=True)),
                "示例值": sample,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["字段", "类型", "非空数", "缺失数", "缺失率(%)", "唯一值数", "示例值"],
    )


def quality_notes(df: pd.DataFrame, overview: pd.DataFrame | None = None) -> list[tuple[str, str]]:
    """生成数据体检结论，返回 ``[(level, message), ...]``，level 为 warning / success。"""
    notes: list[tuple[str, str]] = []
    if overview is None:
        overview = column_overview(df)
    if len(df) == 0:
        return [("warning", "当前数据没有数据行，请撤销或恢复原始数据后继续分析。")]

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows:
        notes.append(
            ("warning", f"发现 {duplicate_rows} 行完全重复的数据，可在「数据清洗 → 重复值处理」中一键去重。")
        )

    missing_cells = int(df.isna().sum().sum())
    if missing_cells:
        missing_fields = int((df.isna().sum() > 0).sum())
        notes.append(
            (
                "warning",
                f"{missing_fields} 个字段存在缺失值，共 {missing_cells} 个单元格；可在「数据清洗 → 缺失值处理」中填充或删除。",
            )
        )
        severe = overview[overview["缺失率(%)"] >= 50]["字段"].tolist()
        if severe:
            shown = "、".join(f"「{field}」" for field in severe[:3])
            suffix = f" 等 {len(severe)} 个字段" if len(severe) > 3 else ""
            notes.append(("warning", f"{shown}{suffix}缺失率达到 50% 及以上，建议评估是否保留。"))

    constant_mask = (overview["唯一值数"] <= 1) & (overview["非空数"] > 0)
    constant_fields = overview.loc[constant_mask, "字段"].tolist()
    if constant_fields:
        shown = "、".join(f"「{field}」" for field in constant_fields[:3])
        suffix = f" 等 {len(constant_fields)} 个字段" if len(constant_fields) > 3 else ""
        notes.append(("warning", f"{shown}{suffix}只有一个取值，对分析区分度有限，可考虑删除或忽略。"))

    if not notes:
        notes.append(("success", "未发现重复行、缺失值或常量列，数据质量良好，可直接开始统计与可视化。"))
    return notes


# ---------------------------------------------------------------------------
# 汇总统计
# ---------------------------------------------------------------------------


def summarize_numeric(
    df: pd.DataFrame,
    columns: Iterable[str],
    metrics: Iterable[str],
) -> pd.DataFrame:
    """对数值字段按所选指标生成“字段 × 指标”汇总表。"""
    selected = list(dict.fromkeys(str(column) for column in columns))
    if not selected:
        raise ValueError("请至少选择一个数值字段。")
    selected_metrics = list(dict.fromkeys(str(metric) for metric in metrics))
    if not selected_metrics:
        raise ValueError("请至少选择一个统计指标。")
    unknown_metrics = [metric for metric in selected_metrics if metric not in SUMMARY_METRICS]
    if unknown_metrics:
        raise ValueError(f"不支持的统计指标：{', '.join(unknown_metrics)}。")
    for column in selected:
        if column not in df.columns:
            raise ValueError(f"字段「{column}」不存在。")
        if not (
            ptypes.is_numeric_dtype(df[column].dtype) and not ptypes.is_bool_dtype(df[column].dtype)
        ):
            raise ValueError(f"字段「{column}」不是数值类型，无法计算所选统计指标。")

    rows: list[dict[str, object]] = []
    for column in selected:
        series = df[column]
        row: dict[str, object] = {"字段": column}
        for metric in selected_metrics:
            code = SUMMARY_METRICS[metric]
            if code == "count":
                row[metric] = int(series.count())
            elif code == "missing":
                row[metric] = int(series.isna().sum())
            elif code == "unique":
                row[metric] = int(series.nunique(dropna=True))
            elif code == "sum":
                row[metric] = float(series.sum()) if len(series) else 0.0
            elif code == "mean":
                row[metric] = float(series.mean()) if len(series) else float("nan")
            elif code == "median":
                row[metric] = float(series.median()) if len(series) else float("nan")
            elif code == "min":
                row[metric] = float(series.min()) if len(series.dropna()) else float("nan")
            elif code == "max":
                row[metric] = float(series.max()) if len(series.dropna()) else float("nan")
            elif code == "std":
                row[metric] = float(series.std()) if len(series.dropna()) >= 2 else float("nan")
            elif code == "q25":
                row[metric] = float(series.quantile(0.25)) if len(series.dropna()) else float("nan")
            elif code == "q75":
                row[metric] = float(series.quantile(0.75)) if len(series.dropna()) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows, columns=["字段", *selected_metrics])


def correlation_matrix(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """所选数值字段的 Pearson 相关系数矩阵。"""
    selected = [column for column in dict.fromkeys(columns) if column in numeric_columns(df)]
    if len(selected) < 2:
        return pd.DataFrame(index=selected, columns=selected, dtype="float64")
    return df[selected].corr(method="pearson", numeric_only=True)


# ---------------------------------------------------------------------------
# 智能默认字段
# ---------------------------------------------------------------------------


def suggest_group_columns(df: pd.DataFrame, limit: int = 1) -> list[str]:
    """优先挑选非 ID、非日期、基数适中的分类字段作为默认分组字段。"""
    if len(df.columns) == 0 or limit <= 0:
        return []
    numeric = set(numeric_columns(df))
    datetime_cols = set(datetime_columns(df))
    columns = [str(column) for column in df.columns]
    category_like = [column for column in columns if column not in numeric and column not in datetime_cols]

    def _is_id_like(column: str) -> bool:
        lowered = column.lower()
        return any(token in lowered for token in _ID_LIKE_TOKENS)

    candidates = [
        column
        for column in category_like
        if 2 <= df[column].nunique(dropna=True) <= 25 and not _is_id_like(column)
    ]
    if not candidates:
        candidates = [column for column in category_like if 2 <= df[column].nunique(dropna=True) <= 50]
    if not candidates:
        candidates = category_like
    if not candidates:
        candidates = [
            column
            for column in columns
            if column not in datetime_cols
            and not _is_id_like(column)
            and 2 <= df[column].nunique(dropna=True) <= 25
        ]
    if not candidates:
        candidates = [column for column in columns if column not in datetime_cols] or columns
    return candidates[:limit]


def suggest_measure_columns(df: pd.DataFrame, limit: int = 2) -> list[str]:
    """优先挑选金额、数量、比率类指标作为默认数值字段。"""
    numeric = numeric_columns(df)
    if not numeric or limit <= 0:
        return []
    eligible = [
        column for column in numeric if not any(token in column.lower() for token in _MEASURE_EXCLUDE)
    ]
    if not eligible:
        eligible = numeric

    def _score(item: tuple[int, str]) -> tuple[int, int]:
        index, column = item
        lowered = column.lower()
        for priority, token in enumerate(_MEASURE_PRIORITY):
            if token in lowered:
                return (priority, index)
        return (len(_MEASURE_PRIORITY), index)

    ranked = [column for _, column in sorted(enumerate(eligible), key=_score)]
    return ranked[:limit]


# ---------------------------------------------------------------------------
# 分组汇总
# ---------------------------------------------------------------------------


def _group_metric_columns(
    group_cols: list[str],
    value_cols: list[str],
    metrics: list[str],
) -> dict[str, list[str]]:
    """计算每个指标对应的输出列名，避免与分组字段重名。"""
    used = set(group_cols)
    mapping: dict[str, list[str]] = {}
    for metric in metrics:
        if metric == "记录数":
            mapping[metric] = [_unique_name("记录数", used)]
        else:
            names: list[str] = []
            for value_col in value_cols:
                names.append(_unique_name(f"{value_col}·{metric}", used))
            mapping[metric] = names
    return mapping


def group_summary(
    df: pd.DataFrame,
    group_cols: Iterable[str],
    value_cols: Iterable[str],
    metrics: Iterable[str],
) -> pd.DataFrame:
    """按分类字段分组，对数值字段做多指标聚合。

    ``metrics`` 含“记录数”时输出每组行数；其余指标输出形如 ``销售额·求和`` 的列。
    未选择数值字段时只允许“记录数”指标。
    """
    groups = list(dict.fromkeys(str(column) for column in group_cols))
    values = list(dict.fromkeys(str(column) for column in value_cols))
    selected_metrics = list(dict.fromkeys(str(metric) for metric in metrics))
    if not groups:
        raise ValueError("请至少选择一个分组字段。")
    if not selected_metrics:
        raise ValueError("请至少选择一个统计指标。")
    for column in groups:
        if column not in df.columns:
            raise ValueError(f"分组字段「{column}」不存在。")
    for column in values:
        if column not in df.columns:
            raise ValueError(f"数值字段「{column}」不存在。")
    unknown_metrics = [metric for metric in selected_metrics if metric not in GROUP_METRICS]
    if unknown_metrics:
        raise ValueError(f"不支持的分组指标：{', '.join(unknown_metrics)}。")
    if not values:
        unsupported = [metric for metric in selected_metrics if metric != "记录数"]
        if unsupported:
            raise ValueError("未选择数值字段时，只能计算「记录数」指标。")
    else:
        for column in values:
            if not (
                ptypes.is_numeric_dtype(df[column].dtype)
                and not ptypes.is_bool_dtype(df[column].dtype)
            ):
                raise ValueError(f"字段「{column}」不是数值类型，无法参与分组聚合。")

    metric_columns = _group_metric_columns(groups, values, selected_metrics)
    if len(df) == 0:
        columns = list(groups)
        for metric in selected_metrics:
            columns.extend(metric_columns[metric])
        return pd.DataFrame(columns=columns)

    grouped = df.groupby(groups, dropna=False, observed=True, sort=False)
    result: pd.DataFrame | None = None
    for metric in selected_metrics:
        if metric == "记录数":
            size_column = metric_columns[metric][0]
            part = grouped.size().rename("__record_count__").reset_index()
            part = part.rename(columns={"__record_count__": size_column})
        else:
            code = GROUP_METRICS[metric]
            part = grouped[values].agg(code).reset_index()
            part = part.rename(columns=dict(zip(values, metric_columns[metric])))
        if result is None:
            result = part
        else:
            result = result.merge(part, on=groups, how="outer", sort=False)
    return result.reset_index(drop=True)


def sort_group_result(
    df: pd.DataFrame,
    sort_by: str,
    ascending: bool = False,
    top_n: int | None = None,
) -> pd.DataFrame:
    """按指标列排序，并可截取前 N 个分组。"""
    if sort_by not in df.columns:
        raise ValueError(f"排序字段「{sort_by}」不在分组结果中。")
    result = df.sort_values(by=sort_by, ascending=ascending, kind="mergesort").reset_index(drop=True)
    if top_n is not None and top_n > 0:
        result = result.head(top_n).reset_index(drop=True)
    return result


def suggested_group_sort_column(result: pd.DataFrame, group_cols: Iterable[str]) -> str:
    """默认按“记录数”排序；没有该列时使用第一个聚合指标列。"""
    if "记录数" in result.columns:
        return "记录数"
    group_set = set(group_cols)
    for column in result.columns:
        if column not in group_set:
            return str(column)
    return str(result.columns[-1])


# ---------------------------------------------------------------------------
# 归类频次
# ---------------------------------------------------------------------------


def category_counts(df: pd.DataFrame, column: str, top_n: int | None = None) -> pd.DataFrame:
    """统计分类字段的频次与占比；缺失值统一归为“（空值）”。"""
    if column not in df.columns:
        raise ValueError(f"字段「{column}」不存在。")
    columns = ["分类值", "频次", "占比(%)"]
    total = len(df)
    if total == 0:
        return pd.DataFrame(columns=columns)

    counts = df[column].value_counts(dropna=False)
    labels = ["（空值）" if pd.isna(value) else str(value) for value in counts.index]
    frequency = pd.DataFrame({"分类值": labels, "频次": counts.to_numpy(dtype="int64")})
    # 极少数混合类型列（如 1 与 "1"）在转成文本后会重名，这里按显示标签合并。
    frequency = (
        frequency.groupby("分类值", as_index=False, sort=False)["频次"].sum().reset_index(drop=True)
    )
    frequency["占比(%)"] = frequency["频次"] / total * 100.0
    frequency = frequency.sort_values("频次", ascending=False, kind="mergesort").reset_index(drop=True)
    if top_n is not None and top_n > 0:
        frequency = frequency.head(top_n).reset_index(drop=True)
    return frequency[columns]
