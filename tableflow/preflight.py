"""上传后的首轮识别与预处理诊断（纯函数，不修改数据）。

这里的结论全部来自当前 DataFrame 的实际取值；未识别的单位、业务主键、
口径等问题会明确列为“需确认”，不会用猜测补齐。
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field as dataclass_field
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

from .analysis import dtype_label

# ---------------------------------------------------------------------------
# 常量与数据类
# ---------------------------------------------------------------------------

DATE_NAME_TOKENS = ("日期", "时间", "年月", "月份", "date", "time", "created", "updated", "入职", "离职", "到期")
ID_NAME_TOKENS = (
    "编号", "序号", "代码", "单号", "工号", "学号", "账号", "证件号", "身份证", "护照号",
    "id", "key", "no.",
)
_KEY_RATIO_THRESHOLD = 0.95

SENSITIVE_NAME_TOKENS = (
    "姓名", "名字", "客户姓名", "联系人", "负责人", "收件人", "收货人", "患者", "医生姓名",
    "教师姓名", "学生姓名", "员工姓名", "手机", "电话", "联系方式", "邮箱", "email", "e-mail",
    "身份证", "证件号", "护照", "住址", "地址", "家庭住址", "银行卡", "卡号", "账号", "账户",
    "工号", "学号", "病历", "社保", "公积金", "出生日期", "出生年月", "生日",
)

CATEGORY_NAME_TOKENS = (
    "类别", "类型", "分类", "状态", "地区", "区域", "城市", "省份", "部门", "职位", "职级",
    "渠道", "方式", "等级", "级别", "是否", "性别", "来源", "阶段", "优先级", "品牌", "供应商",
    "科目", "课程", "班级", "行业", "岗位", "门店", "仓库", "产品", "品类", "分组",
)

UNIT_TOKENS = (
    "万元", "千元", "元", "美元", "港元", "人民币", "kg", "g", "公斤", "斤", "吨", "km", "公里",
    "米", "cm", "mm", "升", "ml", "个", "件", "台", "套", "箱", "包", "瓶", "人", "人次",
    "次", "小时", "分钟", "天", "月", "年", "%", "％", "分", "亩", "平方米", "㎡", "度",
    "GB", "MB",
)

_QUANTITY_TOKENS = (
    "数量", "销量", "库存", "人数", "件数", "客户数", "订单数", "字数", "面积", "重量", "金额",
    "收入", "成本", "费用", "利润", "销售额", "业绩", "预算", "余额", "流量", "花费", "消耗",
)
_RATE_TOKENS = ("率", "占比", "百分比", "比例", "完成度")

_START_END_PAIRS = (
    ("开始", "结束"), ("开始", "完成"), ("起始", "终止"), ("入住", "退房"), ("生效", "到期"),
    ("入职", "离职"), ("创建", "关闭"), ("下单", "发货"), ("发货", "签收"), ("出发", "返程"),
    ("借出", "归还"), ("开课", "结课"), ("开始", "截止"),
)

_DATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("YYYY-MM-DD HH:MM", re.compile(r"^\d{4}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?$")),
    ("YYYY/MM/DD HH:MM", re.compile(r"^\d{4}/\d{1,2}/\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?$")),
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$")),
    ("YYYY/M/D", re.compile(r"^\d{4}/\d{1,2}/\d{1,2}$")),
    ("YYYY.M.D", re.compile(r"^\d{4}\.\d{1,2}\.\d{1,2}$")),
    ("YYYY年M月D日", re.compile(r"^\d{4}年\d{1,2}月\d{1,2}日$")),
    ("YYYY-MM", re.compile(r"^\d{4}-\d{1,2}$")),
    ("YYYY/MM", re.compile(r"^\d{4}/\d{1,2}$")),
    ("YYYYMMDD", re.compile(r"^\d{8}$")),
)

_WEIRD_CHAR = re.compile(r"[\u200b-\u200f\ufeff]")


@dataclass
class FileInfo:
    """上传文件的读取信息。行列数为当前分析工作表的有效数据。"""

    filename: str
    file_type: str
    encoding: str
    delimiter: str
    sheet_names: list[str]
    active_sheet: str
    rows: int
    columns: int
    source_kind: str = "upload"
    header_row: int = 1
    sheet_details: dict[str, dict[str, int]] = dataclass_field(default_factory=dict)

    @property
    def data_area(self) -> str:
        if not self.rows:
            return "无有效数据行"
        return (
            f"第 2–{self.rows + 1} 行 × {self.columns} 列（表头为第 1 行；"
            "读取器移除完全空白行列后的有效区域）"
        )


@dataclass
class FieldProfile:
    """一个字段的识别结果。"""

    name: str
    role: str
    dtype_label: str
    pandas_dtype: str
    missing: int
    missing_rate: float
    unique: int
    non_null: int
    sample: str
    unit: str = "未标注"
    date_format: str = ""
    sensitive: bool = False
    numeric: bool = False
    date_like: bool = False
    categorical: bool = False
    text_like: bool = False
    id_like: bool = False
    key_candidate: bool = False
    numeric_text: bool = False


@dataclass
class KeyCandidate:
    field: str
    unique_ratio: float
    duplicate_rows: int
    missing: int
    non_null: int
    basis: str


@dataclass
class QualityIssue:
    severity: str
    category: str
    field: str
    count: int
    scope: str
    recommendation: str
    needs_confirmation: bool = True
    detail: str = ""


@dataclass
class QualitySummary:
    rows: int
    columns: int
    missing_cells: int
    missing_rate: float
    duplicate_rows: int
    duplicate_rate: float
    missing_fields: int
    outlier_cells: int
    outlier_fields: int
    format_issues: int
    enum_issues: int
    logic_issues: int
    privacy_fields: int
    overall_status: str


@dataclass
class ReportSection:
    key: str
    index: int
    title: str
    status: str
    items: list[str]


@dataclass
class PreflightReport:
    file: FileInfo
    fields: list[FieldProfile]
    key_candidates: list[KeyCandidate]
    numeric_fields: list[str]
    date_fields: list[str]
    categorical_fields: list[str]
    text_fields: list[str]
    sensitive_fields: list[str]
    unit_missing_fields: list[str]
    numeric_text_fields: list[str]
    quality: QualitySummary
    issues: list[QualityIssue]
    sections: list[ReportSection]
    preview: pd.DataFrame
    masked_preview_fields: list[str]

    @property
    def field_names(self) -> list[str]:
        return [profile.name for profile in self.fields]

    @property
    def status(self) -> str:
        return overall_status(self.issues, ignore_privacy=True)


# ---------------------------------------------------------------------------
# 基础判断
# ---------------------------------------------------------------------------


def overall_status(issues: list[QualityIssue], *, ignore_privacy: bool = False) -> str:
    """把问题清单归并为「正常 / 需确认 / 异常」。"""
    relevant = [issue for issue in issues if not (ignore_privacy and issue.category == "隐私提示")]
    if any(issue.severity == "异常" for issue in relevant):
        return "异常"
    if relevant:
        return "需确认"
    return "正常"


def _id_like(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ID_NAME_TOKENS)


def _category_name(name: str) -> bool:
    return any(token in name for token in CATEGORY_NAME_TOKENS)


def _parse_dates(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce")


def _date_parse_ratio(series: pd.Series) -> float:
    values = series.dropna()
    if values.empty:
        return 0.0
    try:
        parsed = _parse_dates(values)
    except Exception:
        return 0.0
    return float(parsed.notna().mean())


def _date_format_code(text: str) -> str | None:
    value = str(text).strip()
    for code, pattern in _DATE_PATTERNS:
        if pattern.match(value):
            return code
    return None


def _date_format_counts(series: pd.Series) -> Counter[str]:
    counts: Counter[str] = Counter()
    for value in series.dropna().astype(str):
        code = _date_format_code(value)
        if code:
            counts[code] += 1
    return counts


def _is_date_like(series: pd.Series, name: str) -> bool:
    if ptypes.is_datetime64_any_dtype(series.dtype):
        return True
    if ptypes.is_bool_dtype(series.dtype) or ptypes.is_numeric_dtype(series.dtype):
        return False
    values = series.dropna()
    if values.empty:
        return False
    name_hint = any(token in name.lower() for token in DATE_NAME_TOKENS)
    if name_hint:
        return _date_parse_ratio(series) >= 0.8
    # 没有日期 / 时间类字段名时，先做轻量的格式抽样，再解析；
    # 不把 8 位纯数字编码（YYYYMMDD 形式）自动当作日期，避免误判流水号 / 产品编码。
    sample = values.astype(str).head(500)
    regex_ratio = sum(
        1 for value in sample if (code := _date_format_code(value)) and code != "YYYYMMDD"
    ) / min(len(values), 500)
    if regex_ratio < 0.8:
        return False
    return _date_parse_ratio(series) >= 0.8


def _numeric_text_info(series: pd.Series) -> tuple[float, int]:
    values = series.dropna().astype(str).str.strip()
    if values.empty:
        return 0.0, 0
    cleaned = values.str.replace(r"[,\s，]", "", regex=True)
    cleaned = cleaned.str.replace(r"^[¥￥$€£]", "", regex=True)
    cleaned = cleaned.str.replace(r"[%％]$", "", regex=True)
    parsed = pd.to_numeric(cleaned, errors="coerce")
    numeric_count = int(parsed.notna().sum())
    return numeric_count / len(values), numeric_count


def _sensitive_by_name(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in SENSITIVE_NAME_TOKENS)


def _sensitive_by_values(series: pd.Series) -> bool:
    """只对文本字段的前 200 个非空值做保守模式检查。"""
    if ptypes.is_numeric_dtype(series.dtype) or ptypes.is_datetime64_any_dtype(series.dtype):
        return False
    values = series.dropna().astype(str).str.strip().head(200)
    if values.empty:
        return False
    checks = (
        values.str.match(r"^1[3-9]\d{9}$", na=False).mean(),
        values.str.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", na=False).mean(),
        values.str.match(r"^\d{17}[\dXx]$", na=False).mean(),
    )
    return any(float(ratio) >= 0.8 for ratio in checks)


def _mask_value(value: Any, name: str) -> Any:
    if pd.isna(value):
        return value
    text = str(value)
    if not text:
        return text
    lowered = name.lower()
    if any(token in lowered for token in ("手机", "电话", "联系方式", "phone", "mobile")):
        digits = re.sub(r"\D", "", text)
        if len(digits) >= 7:
            return f"{digits[:3]}****{digits[-4:]}"
        return "****"
    if any(token in lowered for token in ("邮箱", "email", "e-mail", "mail")):
        if "@" in text:
            local, domain = text.split("@", 1)
            return f"{local[:2] or '*'}***@{domain}"
        return "***"
    if any(token in lowered for token in ("身份证", "证件号", "护照", "银行卡", "卡号", "账号", "账户")):
        if len(text) >= 8:
            return f"{text[:3]}****{text[-4:]}"
        return "****"
    if any(token in lowered for token in ("地址", "住址", "门牌")):
        return f"{text[:3]}***" if len(text) > 3 else "***"
    if any(token in lowered for token in ("姓名", "名字", "联系人", "负责人", "患者", "收件人", "收货人")):
        return f"{text[0]}**" if len(text) > 1 else "*"
    if len(text) > 4:
        return f"{text[:2]}***{text[-2:]}"
    return "***"


def _detect_unit(name: str) -> str:
    match = re.search(r"[（(]\s*([^()（）]{1,12})\s*[)）]\s*$", name)
    if match:
        candidate = match.group(1).strip()
        if candidate in UNIT_TOKENS or any(candidate.lower() == token.lower() for token in UNIT_TOKENS):
            return candidate
    lowered = name.lower().strip()
    for token in sorted(UNIT_TOKENS, key=len, reverse=True):
        if not lowered.endswith(token.lower()) or len(lowered) <= len(token):
            continue
        # 只接受带分隔符的后缀，避免把「晋升」的「升」、「评分的「分」、「满意度」的「度」
        # 误识别成单位；没有分隔符时宁可如实显示“未标注”。
        prefix = name[: -len(token)]
        if prefix and prefix[-1] in " _-/(（":
            return token
    return "未标注"


_MULTI_SPACE_TEXT = "[ \t\u3000]{2,}"
_WEIRD_CHAR_TEXT = "[\u200b-\u200f\ufeff]"
_MULTI_SPACE = re.compile(_MULTI_SPACE_TEXT)


def _needs_text_cleanup(value: str) -> bool:
    text = str(value)
    return (
        text != text.strip()
        or bool(_MULTI_SPACE.search(text))
        or bool(_WEIRD_CHAR.search(text))
    )


def _whitespace_count(series: pd.Series) -> int:
    values = series.dropna().astype(str)
    if values.empty:
        return 0
    try:
        serial = values
        has_edge = serial != serial.str.strip()
        has_double = serial.str.contains(_MULTI_SPACE_TEXT, regex=True, na=False)
        has_weird = serial.str.contains(_WEIRD_CHAR_TEXT, regex=True, na=False)
        return int((has_edge | has_double | has_weird).sum())
    except Exception:
        # 不同正则引擎对个别字符支持不一致时，回退到逐值检查。
        return int(values.map(_needs_text_cleanup).sum())


def _enum_variants(series: pd.Series) -> tuple[int, int, list[str]]:
    """检测仅因大小写/空白/全半角不同而产生的取值变体。"""
    counts: dict[str, Counter[str]] = {}
    for value in series.dropna().astype(str):
        normalized = unicodedata.normalize("NFKC", value)
        normalized = re.sub(r"\s+", " ", normalized).strip().casefold()
        counts.setdefault(normalized, Counter())[value] += 1
    inconsistent = {key: counter for key, counter in counts.items() if len(counter) > 1}
    affected = 0
    examples: list[str] = []
    for key, counter in inconsistent.items():
        # 以组内出现最多的写法（并列时优先等于规范写法的值）作为临时规范值；
        # 问题数量 = 与规范写法不同的单元格数，避免把正常写法也算成问题。
        canonical, canonical_count = max(
            counter.items(),
            key=lambda item: (item[1], item[0] == key, item[0] == item[0].strip()),
        )
        affected += sum(counter.values()) - canonical_count
        variants = sorted(counter, key=lambda item: (-counter[item], item))
        if len(variants) > 1:
            examples.append(" / ".join(variants[:3]))
    return affected, len(inconsistent), examples[:2]


def _format_number(value: float) -> str:
    if pd.isna(value):
        return "—"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


# ---------------------------------------------------------------------------
# 字段识别
# ---------------------------------------------------------------------------


def profile_fields(df: pd.DataFrame) -> list[FieldProfile]:
    """逐字段识别类型、单位、日期格式、主键候选、分类字段与隐私风险。"""
    total = len(df)
    profiles: list[FieldProfile] = []
    for column in df.columns:
        name = str(column)
        series = df[column]
        dtype = dtype_label(series)
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        missing_rate = round(missing / total * 100, 2) if total else 0.0
        unique = int(series.nunique(dropna=True))
        numeric = bool(ptypes.is_numeric_dtype(series.dtype) and not ptypes.is_bool_dtype(series.dtype))
        date_like = _is_date_like(series, name)
        text_like = not (
            numeric
            or date_like
            or ptypes.is_bool_dtype(series.dtype)
            or ptypes.is_datetime64_any_dtype(series.dtype)
        )
        name_id_like = _id_like(name)
        sensitive = _sensitive_by_name(name) or _sensitive_by_values(series)
        ratio = unique / non_null if non_null else 0.0
        key_candidate = bool(
            name_id_like
            and not sensitive
            and non_null > 0
            and ratio >= _KEY_RATIO_THRESHOLD
        )
        numeric_text = False
        if text_like and not sensitive and not name_id_like and not date_like:
            numeric_ratio, numeric_count = _numeric_text_info(series)
            numeric_text = bool(numeric_ratio >= 0.8 and numeric_count > 0)
        is_boolean = bool(ptypes.is_bool_dtype(series.dtype))
        categorical = bool(
            not sensitive
            and not name_id_like
            and not key_candidate
            and not numeric
            and not date_like
            and (text_like or is_boolean)
            and 2 <= unique <= 50
            and (unique < non_null or _category_name(name) or is_boolean)
        )

        if sensitive:
            role = "敏感字段"
        elif key_candidate:
            role = "主键候选"
        elif name_id_like:
            role = "ID/编号"
        elif numeric:
            role = "数值字段"
        elif date_like:
            role = "日期字段"
        elif categorical:
            role = "分类字段"
        elif ptypes.is_bool_dtype(series.dtype):
            role = "布尔字段"
        elif text_like:
            role = "文本字段"
        else:
            role = dtype

        if date_like:
            if ptypes.is_datetime64_any_dtype(series.dtype):
                date_format = "日期时间（已解析）"
            else:
                formats = _date_format_counts(series)
                if not formats:
                    date_format = "未识别具体格式（可解析为日期）"
                elif len(formats) == 1:
                    date_format = next(iter(formats))
                else:
                    date_format = "多种格式：" + "、".join(formats)
        else:
            date_format = ""

        sample = ""
        values = series.dropna()
        if not values.empty:
            raw_sample = str(values.iloc[0]).replace("\n", " ").strip()
            if sensitive:
                raw_sample = str(_mask_value(raw_sample, name))
            if len(raw_sample) > 40:
                raw_sample = raw_sample[:39] + "…"
            sample = raw_sample

        unit = _detect_unit(name) if numeric or text_like else "未标注"
        profiles.append(
            FieldProfile(
                name=name,
                role=role,
                dtype_label=dtype,
                pandas_dtype=str(series.dtype),
                missing=missing,
                missing_rate=missing_rate,
                unique=unique,
                non_null=non_null,
                sample=sample,
                unit=unit,
                date_format=date_format,
                sensitive=sensitive,
                numeric=numeric,
                date_like=date_like,
                categorical=categorical,
                text_like=text_like,
                id_like=name_id_like,
                key_candidate=key_candidate,
                numeric_text=numeric_text,
            )
        )
    return profiles


def shape_preview(df: pd.DataFrame, profiles: list[FieldProfile], rows: int = 3) -> tuple[pd.DataFrame, list[str]]:
    """返回脱敏后的前几行样例与已脱敏字段名。"""
    preview = df.head(rows).copy(deep=True)
    masked: list[str] = []
    for profile in profiles:
        if not profile.sensitive or profile.name not in preview.columns:
            continue
        masked.append(profile.name)
        preview[profile.name] = preview[profile.name].map(lambda value: _mask_value(value, profile.name))
    return preview, masked


# ---------------------------------------------------------------------------
# 数据质量检查
# ---------------------------------------------------------------------------


def _add_issue(
    issues: list[QualityIssue],
    *,
    severity: str,
    category: str,
    field: str,
    count: int,
    scope: str,
    recommendation: str,
    detail: str = "",
) -> None:
    issues.append(
        QualityIssue(
            severity=severity,
            category=category,
            field=field,
            count=int(count),
            scope=scope,
            recommendation=recommendation,
            needs_confirmation=True,
            detail=detail,
        )
    )


def _check_issues(
    df: pd.DataFrame, fields: list[FieldProfile]
) -> tuple[list[QualityIssue], list[KeyCandidate], dict[str, int]]:
    issues: list[QualityIssue] = []
    total_rows = len(df)
    total_cells = total_rows * df.shape[1] if total_rows else 0
    stats = {"outlier_cells": 0, "outlier_fields": 0, "format_issues": 0, "enum_issues": 0, "logic_issues": 0}

    # 1) 缺失值
    for profile in fields:
        if profile.missing <= 0:
            continue
        severity = "异常" if profile.missing_rate >= 50 else "需确认"
        _add_issue(
            issues,
            severity=severity,
            category="缺失值",
            field=profile.name,
            count=profile.missing,
            scope=f"缺失率 {profile.missing_rate:.2f}%；非空 {profile.non_null:,} 个",
            recommendation=(
                "先确认业务含义。数值字段可选均值 / 中位数填充或删除相应行；分类字段可用众数或业务常量；"
                "缺失率达到 50% 及以上的字段建议先评估是否删除或补录。"
            ),
            detail="缺失不参与求和、均值等聚合，但会在分组时作为单独分组保留。",
        )

    # 2) 重复行
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows:
        _add_issue(
            issues,
            severity="异常",
            category="重复行",
            field="（整行）",
            count=duplicate_rows,
            scope=f"按全部字段判重；重复率 {duplicate_rows / total_rows * 100:.2f}%",
            recommendation="确认是否为真实重复记录；若确需去重，建议保留首次或末次后删除重复行，并保留原始副本。",
        )

    # 3) 数值异常值（IQR 1.5 倍规则）
    numeric_profiles = [
        profile
        for profile in fields
        if profile.numeric
        and not profile.sensitive
        and not profile.id_like
        and not profile.key_candidate
    ]
    for profile in numeric_profiles:
        series = pd.to_numeric(df[profile.name], errors="coerce")
        valid = series.dropna()
        if valid.empty:
            continue
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (valid < lower) | (valid > upper)
        count = int(mask.sum())
        if count:
            stats["outlier_cells"] += count
            stats["outlier_fields"] += 1
            _add_issue(
                issues,
                severity="需确认",
                category="异常值（IQR）",
                field=profile.name,
                count=count,
                scope=f"Q1={_format_number(q1)}，Q3={_format_number(q3)}；IQR 边界 [{_format_number(lower)}, {_format_number(upper)}]",
                recommendation="IQR 仅作为筛查，不代表一定是错误；先核对业务原因，确认后可保留、缩尾至边界或删除异常行。",
                detail=f"异常率 {count / len(valid) * 100:.2f}%（以该字段非空值为分母）。",
            )

    # 4) 格式 / 类型问题
    for profile in fields:
        if profile.sensitive:
            continue
        series = df[profile.name]
        if profile.date_like and not ptypes.is_datetime64_any_dtype(series.dtype):
            formats = _date_format_counts(series)
            if len(formats) > 1:
                stats["format_issues"] += 1
                desc = "、".join(f"{code}（{number:,}）" for code, number in formats.most_common())
                _add_issue(
                    issues,
                    severity="需确认",
                    category="格式不一致",
                    field=profile.name,
                    count=sum(formats.values()),
                    scope=f"日期格式：{desc}",
                    recommendation="确认年月日顺序后统一为 YYYY-MM-DD；无法解析的值是否置空需由你确认。",
                )
        elif profile.text_like:
            ratio, numeric_count = _numeric_text_info(series)
            if profile.numeric_text:
                stats["format_issues"] += 1
                _add_issue(
                    issues,
                    severity="需确认",
                    category="类型/格式",
                    field=profile.name,
                    count=numeric_count,
                    scope=f"{ratio * 100:.1f}% 的非空值可解析为数字，但当前是文本类型",
                    recommendation="确认是否需要转换为数值；若实际含单位、百分号或千分位，请先说明单位口径，再由你确认换算。",
                )
            elif 0.0 < ratio < 0.8 and numeric_count >= 2:
                stats["format_issues"] += 1
                _add_issue(
                    issues,
                    severity="需确认",
                    category="格式不一致",
                    field=profile.name,
                    count=profile.non_null - numeric_count,
                    scope=f"{ratio * 100:.1f}% 的值可解析为数字，其余为文本",
                    recommendation="确认非数字值的含义（例如“缺考”“未提交”）；转换为数值前请确定这些值按缺失还是按约定值处理。",
                )

    # 5) 枚举不一致 + 文本空白/特殊字符
    for profile in fields:
        if not profile.text_like or profile.sensitive:
            continue
        series = df[profile.name]
        # 只对低基数文本字段做枚举变体检查；高基数自由文本不构成枚举。
        affected, groups, examples = (0, 0, []) if not profile.categorical else _enum_variants(series)
        if affected >= 1 and groups:
            stats["enum_issues"] += 1
            _add_issue(
                issues,
                severity="需确认",
                category="枚举不一致",
                field=profile.name,
                count=affected,
                scope=f"{groups} 组仅大小写 / 空白 / 全半角不同的取值；示例：" + "；".join(examples),
                recommendation="确认规范写法后统一取值；本报告不会擅自合并类别，合并前请确认映射关系。",
            )
        whitespace = _whitespace_count(series)
        if whitespace:
            _add_issue(
                issues,
                severity="需确认",
                category="文本格式",
                field=profile.name,
                count=whitespace,
                scope="存在首尾空白、连续空白或零宽字符",
                recommendation="建议去首尾空白、合并连续空白、空串转缺失；特殊字符仅在确认用途后移除，避免破坏业务编码。",
            )

    # 6) 逻辑 / 范围校验
    for profile in numeric_profiles:
        name = profile.name
        series = pd.to_numeric(df[name], errors="coerce")
        # 负的数量 / 金额
        if any(token in name for token in _QUANTITY_TOKENS):
            negatives = series < 0
            count = int(negatives.sum())
            if count:
                stats["logic_issues"] += 1
                _add_issue(
                    issues,
                    severity="需确认",
                    category="逻辑/范围",
                    field=name,
                    count=count,
                    scope=f"存在 {count:,} 个负值；最小值 {_format_number(float(series.min()))}",
                    recommendation="确认负值是否为退款、冲销或录入错误；如为错误，请确认后再修正，不要直接删行。",
                )
        # 比率 / 百分比口径
        if any(token in name for token in _RATE_TOKENS):
            out_of_range = (series < 0) | (series > 100)
            count = int(out_of_range.sum())
            if count:
                stats["logic_issues"] += 1
                _add_issue(
                    issues,
                    severity="需确认",
                    category="逻辑/范围",
                    field=name,
                    count=count,
                    scope=f"存在超出 0–100 的取值；最小值 {_format_number(float(series.min()))}，最大值 {_format_number(float(series.max()))}",
                    recommendation="确认比率口径是百分数（0–100）还是小数（0–1）；超出 100 是否为合理超额，请先确认。",
                )
        # 折扣口径
        if "折扣" in name:
            over_one = series > 1
            count = int(over_one.sum())
            if count:
                stats["logic_issues"] += 1
                _add_issue(
                    issues,
                    severity="需确认",
                    category="逻辑/范围",
                    field=name,
                    count=count,
                    scope="存在大于 1 的折扣取值",
                    recommendation="确认折扣使用 0–1 小数还是 1–10 折；统一口径后再计算成交金额，避免量纲错误。",
                )
        # 年龄常见范围
        if "年龄" in name:
            invalid = (series < 0) | (series > 120)
            count = int(invalid.sum())
            if count:
                stats["logic_issues"] += 1
                _add_issue(
                    issues,
                    severity="需确认",
                    category="逻辑/范围",
                    field=name,
                    count=count,
                    scope="小于 0 或大于 120",
                    recommendation="核对年龄单位与录入值；如为特殊业务口径请说明。",
                )

    # 日期先后关系
    date_profiles = [profile for profile in fields if profile.date_like and not profile.sensitive]
    for start_token, end_token in _START_END_PAIRS:
        starts = [profile for profile in date_profiles if start_token in profile.name]
        ends = [profile for profile in date_profiles if end_token in profile.name]
        if not starts or not ends:
            continue
        for start_profile in starts:
            for end_profile in ends:
                if start_profile.name == end_profile.name:
                    continue
                start_values = _parse_dates(df[start_profile.name])
                end_values = _parse_dates(df[end_profile.name])
                invalid = end_values < start_values
                count = int((invalid & start_values.notna() & end_values.notna()).sum())
                if count:
                    stats["logic_issues"] += 1
                    _add_issue(
                        issues,
                        severity="异常",
                        category="逻辑/范围",
                        field=f"{start_profile.name} → {end_profile.name}",
                        count=count,
                        scope=f"结束时间早于开始时间 {count:,} 行",
                        recommendation="确认为同一业务对象的两端日期；不应出现负时长。核对后修正，无法确认时先保留并标注。",
                    )

    # 7) 主键候选唯一性
    key_candidates: list[KeyCandidate] = []
    for profile in fields:
        if not profile.key_candidate:
            continue
        series = df[profile.name]
        non_null = int(series.notna().sum())
        unique = int(series.nunique(dropna=True))
        duplicates = max(0, non_null - unique)
        ratio = unique / non_null if non_null else 0.0
        basis_parts = [f"字段名含编号 / ID 类特征", f"非空值唯一率 {ratio * 100:.1f}%"]
        if profile.missing:
            basis_parts.append(f"缺失 {profile.missing} 行")
        if duplicates:
            basis_parts.append(f"重复 {duplicates} 行")
        key_candidates.append(
            KeyCandidate(
                field=profile.name,
                unique_ratio=round(ratio * 100, 2),
                duplicate_rows=duplicates,
                missing=profile.missing,
                non_null=non_null,
                basis="；".join(basis_parts),
            )
        )
        if duplicates or (profile.missing and ratio < 1):
            _add_issue(
                issues,
                severity="需确认",
                category="唯一性校验",
                field=profile.name,
                count=duplicates + (profile.missing if ratio < 1 else 0),
                scope=f"唯一率 {ratio * 100:.1f}%；重复 {duplicates} 行；缺失 {profile.missing} 行",
                recommendation="确认是否为主键；若作为主键，需要按该字段去重或改用业务组合键，不能自动断定。",
            )

    # 8) 隐私提示
    sensitive_fields = [profile.name for profile in fields if profile.sensitive]
    if sensitive_fields:
        _add_issue(
            issues,
            severity="需确认",
            category="隐私提示",
            field="、".join(sensitive_fields[:6]) + (" 等" if len(sensitive_fields) > 6 else ""),
            count=len(sensitive_fields),
            scope=f"检测到 {len(sensitive_fields)} 个疑似敏感字段；首轮样例与字段示例值已做脱敏显示",
            recommendation="分享、截图或外发前建议脱敏：姓名仅保留姓氏，手机号保留前 3 后 4，证件 / 银行卡保留前后少量位；导出文件也请谨慎处理。",
        )

    # 按异常优先、原始检查顺序稳定排序
    issues.sort(key=lambda issue: 0 if issue.severity == "异常" else 1)
    return issues, key_candidates, stats


# ---------------------------------------------------------------------------
# 报告各章节
# ---------------------------------------------------------------------------


def _fmt_field_list(fields: list[str], limit: int | None = None) -> str:
    if not fields:
        return "无"
    shown = fields if limit is None else fields[:limit]
    text = "、".join(f"「{field}」" for field in shown)
    if limit is not None and len(fields) > limit:
        text += f" 等 {len(fields)} 个"
    return text


def _format_distribution(fields: list[FieldProfile]) -> str:
    roles = Counter(profile.role for profile in fields)
    return "、".join(f"{role} {count} 个" for role, count in roles.items())


def _build_sections(
    file: FileInfo,
    df: pd.DataFrame,
    fields: list[FieldProfile],
    key_candidates: list[KeyCandidate],
    issues: list[QualityIssue],
    stats: dict[str, int],
) -> list[ReportSection]:
    rows, columns = len(df), df.shape[1]
    total_cells = rows * columns if rows else 0
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    missing_rate = missing_cells / total_cells * 100 if total_cells else 0.0
    duplicate_rate = duplicate_rows / rows * 100 if rows else 0.0
    total_issue_count = len(issues)
    severity_counts = Counter(issue.severity for issue in issues)
    sensitive_fields = [profile.name for profile in fields if profile.sensitive]
    numeric_profiles = [
        profile
        for profile in fields
        if profile.numeric and not profile.sensitive and not profile.id_like and not profile.key_candidate
    ]
    numeric_fields = [profile.name for profile in numeric_profiles]
    date_fields = [profile.name for profile in fields if profile.date_like]
    categorical_fields = [profile.name for profile in fields if profile.categorical]
    text_fields = [profile.name for profile in fields if profile.text_like]
    unit_missing = [profile.name for profile in numeric_profiles if profile.unit == "未标注"]
    numeric_text_fields = [profile.name for profile in fields if profile.numeric_text]
    missing_fields = [profile for profile in fields if profile.missing > 0]
    format_issue_fields = [issue for issue in issues if issue.category in {"格式不一致", "类型/格式"}]
    enum_issue_fields = [issue for issue in issues if issue.category == "枚举不一致"]
    logic_issues = [issue for issue in issues if issue.category in {"逻辑/范围", "唯一性校验"}]
    outlier_issues = [issue for issue in issues if issue.category == "异常值（IQR）"]
    text_format_issues = [issue for issue in issues if issue.category == "文本格式"]
    data_status = overall_status(issues, ignore_privacy=True)
    all_status = overall_status(issues)

    sections: list[ReportSection] = []

    # 1. 读取识别
    multi_sheet = len(file.sheet_names) > 1
    is_workbook = "XLSX" in file.file_type
    sheet_label = (
        "、".join(file.sheet_names) or "（未提供）"
        if is_workbook
        else f"不适用（文本文件按单表解析，逻辑表：「{file.active_sheet}」）"
    )
    items = [
        f"文件：{file.filename}；来源：{'内置示例' if file.source_kind == 'sample' else '上传文件'}；类型：{file.file_type}",
        f"编码：{file.encoding}；分隔符：{file.delimiter}",
        f"工作表：{sheet_label}；当前分析：「{file.active_sheet}」",
        f"表头行：第 {file.header_row} 行；数据区域：{file.data_area}",
        f"样例：前 {min(3, rows)} 行，已生成{'脱敏' if sensitive_fields else ''}预览",
    ]
    if multi_sheet:
        items.append("检测到多个工作表：当前只分析当前工作表，多表合并 / 关联需你先确认表间关系与关联键。")
    if file.encoding.startswith("Latin-1"):
        items.append("编码使用 Latin-1 回退，中文可能无法正确显示；请确认是否为 UTF-8 / GB18030 后再分析。")
    sections.append(
        ReportSection(
            key="read",
            index=1,
            title="读取识别",
            status="需确认" if multi_sheet or file.encoding.startswith("Latin-1") else "正常",
            items=items,
        )
    )

    # 2. 字段识别
    key_items = [
        f"唯一率 {candidate.unique_ratio:.1f}%" + (f"，重复 {candidate.duplicate_rows} 行" if candidate.duplicate_rows else "")
        + (f"，缺失 {candidate.missing} 行" if candidate.missing else "")
        for candidate in key_candidates
    ]
    field_items = [
        f"共 {columns} 个字段；类型角色：{_format_distribution(fields)}",
        f"字段明细（类型、单位、角色、缺失率、唯一值、示例值）见下方「字段识别表」；完整字段名：{_fmt_field_list([profile.name for profile in fields])}",
        f"日期字段与格式：{('；'.join(f'「{profile.name}」{profile.date_format}' for profile in fields if profile.date_like)) or '未识别到日期字段'}",
        f"单位：{('、'.join(f'「{profile.name}」({profile.unit})' for profile in fields if profile.unit != '未标注')) or '所有字段均未在字段名中标注单位'}",
        "主键 / 唯一键候选："
        + (
            "；".join(
                f"「{candidate.field}」（{item}）"
                for candidate, item in zip(key_candidates, key_items)
            )
            if key_candidates
            else "未识别到明显的单字段主键候选（可能是多字段组合键，需你确认）"
        ),
        f"分类字段候选：{_fmt_field_list(categorical_fields) if categorical_fields else '无低基数分类字段'}",
        f"疑似敏感字段（字段示例与样例已脱敏）：{_fmt_field_list(sensitive_fields) if sensitive_fields else '未发现'}",
    ]
    if unit_missing and numeric_profiles:
        field_items.append(f"未标注单位：{_fmt_field_list(unit_missing)}；涉及金额 / 数量换算时请先确认单位，本报告不擅自换算。")
    sections.append(
        ReportSection(
            key="fields",
            index=2,
            title="字段识别",
            status="需确认" if (unit_missing or key_candidates or sensitive_fields) else "正常",
            items=field_items,
        )
    )

    # 3. 质量检查
    missing_fields_text = (
        "；".join(f"「{profile.name}」{profile.missing} 格（{profile.missing_rate:.1f}%）" for profile in missing_fields[:8])
        or "无缺失"
    )
    if len(missing_fields) > 8:
        missing_fields_text += f" 等 {len(missing_fields)} 个字段"
    outlier_text = (
        "；".join(f"「{issue.field}」{issue.count} 个" for issue in outlier_issues)
        or "未检出（IQR 1.5 倍规则；IQR=0 的字段不做异常判断）"
    )
    issue_category_counts = Counter(issue.category for issue in issues if issue.category != "隐私提示")
    category_text = "、".join(f"{category} {count} 项" for category, count in issue_category_counts.items()) or "无"
    quality_items = [
        f"总行数 {rows:,}；总列数 {columns}；缺失单元格 {missing_cells:,}/{total_cells:,}（缺失率 {missing_rate:.2f}%）",
        f"重复行 {duplicate_rows:,} 行（重复率 {duplicate_rate:.2f}%，按全部字段判重）",
        f"缺失字段：{missing_fields_text}",
        f"异常值（IQR 1.5 倍）：{outlier_text}",
        f"格式不一致 / 类型待转换：{len(format_issue_fields)} 项；枚举不一致：{len(enum_issue_fields)} 项；逻辑 / 范围与唯一性：{len(logic_issues)} 项",
        f"问题类别概览：{category_text}",
        "空值、异常值、格式、枚举和逻辑冲突均只报告，不修改数据；完整问题与数量见下方问题清单。",
    ]
    sections.append(
        ReportSection(key="quality", index=3, title="质量检查", status=data_status, items=quality_items)
    )

    # 4. 清洗建议
    clean_items: list[str] = []
    if duplicate_rows:
        clean_items.append(
            f"去重：建议先确认重复原因；若为重复记录，可按全部字段判定并保留首次或末次（当前重复 {duplicate_rows} 行，删除后剩 {rows - duplicate_rows} 行，需你确认）。"
        )
    else:
        clean_items.append("去重：未发现完全重复行，无需处理。")
    if missing_fields:
        numeric_missing = [profile for profile in missing_fields if profile.numeric and not profile.sensitive]
        text_missing = [profile for profile in missing_fields if not profile.numeric]
        parts = []
        if numeric_missing:
            parts.append(
                f"数值字段 {_fmt_field_list([profile.name for profile in numeric_missing])}：先确认业务含义，可选均值 / 中位数填充，或删除对应行；不建议默认填 0。"
            )
        if text_missing:
            parts.append(f"文本 / 分类字段 {_fmt_field_list([profile.name for profile in text_missing])}：可用众数或业务常量（如“未知”）填充，缺失本身也可作为单独类别。")
        high_missing = [profile.name for profile in fields if profile.missing_rate >= 50]
        if high_missing:
            parts.append(f"高缺失字段 {_fmt_field_list(high_missing)}：建议先评估是否删除该字段或补录。")
        clean_items.append("缺失值处理建议：" + "；".join(parts))
    else:
        clean_items.append("缺失值处理建议：无缺失值，无需填充或删除。")
    if outlier_issues:
        clean_items.append(
            "异常值处理建议："
            + "；".join(f"「{issue.field}」{issue.count} 个（IQR 边界 {issue.scope}）" for issue in outlier_issues)
            + "。先核对业务原因；确认后可保留、缩尾至边界或删除异常行，任何选择都需确认。"
        )
    else:
        clean_items.append("异常值处理建议：IQR 规则下未检出异常值；仍建议对关键指标做业务核对。")
    if text_format_issues:
        clean_items.append(
            "空白 / 特殊字符清理建议："
            + "；".join(f"「{issue.field}」{issue.count} 格" for issue in text_format_issues)
            + "。建议去首尾空白、合并连续空白、空串转缺失；零宽 / 控制字符确认后再移除。"
        )
    else:
        clean_items.append("空白 / 特殊字符清理：未发现首尾空白、连续空白或零宽字符。")
    if enum_issue_fields:
        clean_items.append(
            "文本规范化建议："
            + "；".join(f"「{issue.field}」存在 {issue.scope}" for issue in enum_issue_fields)
            + "。请确认规范写法及映射关系后再合并，报告不自动判断同义值。"
        )
    else:
        clean_items.append("文本规范化：未发现仅由大小写 / 空白 / 全半角不同造成的枚举变体。")
    clean_items.append("以上清洗动作均需你确认策略后才会执行；本轮仅报告，不修改原始数据。")
    sections.append(
        ReportSection(
            key="clean",
            index=4,
            title="数据清洗建议",
            status="需确认" if data_status != "正常" else "正常",
            items=clean_items,
        )
    )

    # 5. 数据转换
    date_descriptions = "；".join(
        f"「{profile.name}」{profile.date_format}" for profile in fields if profile.date_like
    ) or "未识别到日期字段"
    recognized_units = [profile for profile in fields if profile.unit != "未标注"]
    if not recognized_units:
        unit_text = "未在字段名中识别到明确单位；如金额为万元 / 分、数量为箱 / 件等，请提供字段与换算系数，本应用不会自动猜测或换算。"
    else:
        unit_text = (
            "已在字段名中识别到单位："
            + "、".join(f"「{profile.name}」({profile.unit})" for profile in recognized_units)
            + "；如不同字段单位不一致，请确认换算关系后再统一，报告不自动换算。"
        )
    merge_candidates = [profile.name for profile in fields if profile.text_like and not profile.sensitive and not profile.date_like]
    split_candidates: list[str] = []
    for profile in fields:
        if not profile.text_like or profile.sensitive or profile.date_like:
            continue
        values = df[profile.name].dropna().astype(str).head(200)
        if values.empty:
            continue
        for separator in ("/", "-", "_", "|", "、", ";"):
            if values.str.contains(re.escape(separator), regex=True).mean() >= 0.8:
                split_candidates.append(f"「{profile.name}」（分隔符 {separator}）")
                break
    transformation_items = [
        f"类型转换候选：{_fmt_field_list(numeric_text_fields) if numeric_text_fields else '未发现文本型数字字段'}；日期类字段：{_fmt_field_list(date_fields) if date_fields else '无'}。",
        f"日期标准化：{date_descriptions}。建议统一为 YYYY-MM-DD（若有时间则统一时区与格式）；是否转换需你确认。",
        f"单位统一：{unit_text}",
        f"分类编码：候选分类字段 {_fmt_field_list(categorical_fields[:8]) if categorical_fields else '无'}；如编码为整数，应保留原字段与映射表，并由你确认。",
        f"计算列：可用数值字段 {_fmt_field_list(numeric_fields[:8]) if numeric_fields else '无'}；业务公式（例如数量 × 单价）不能由系统替你假设，需你提供并确认。",
        f"合并 / 拆分列：可合并的文本字段 {_fmt_field_list(merge_candidates[:8]) if merge_candidates else '无'}；可能可拆分的字段 {('、'.join(split_candidates[:6])) or '未发现稳定的分隔符模式'}。需指定目标列名、分隔符与命名规则。",
        f"行列转置：当前 {rows} 行 × {columns} 列；转置会改变字段语义，仅在“字段即记录”的场景下建议使用，需你确认。",
        "以上转换均未在首轮自动执行；选择下方需求并确认策略后，才会在独立分析副本或工作数据中处理。",
    ]
    sections.append(
        ReportSection(
            key="transform",
            index=5,
            title="数据转换建议",
            status="需确认" if (
                numeric_text_fields or date_fields or numeric_fields or categorical_fields
                or merge_candidates or split_candidates
            ) else "正常",
            items=transformation_items,
        )
    )

    # 6. 数据校验
    uniqueness_text = (
        "；".join(
            f"「{candidate.field}」唯一率 {candidate.unique_ratio:.1f}%"
            + (f"，重复 {candidate.duplicate_rows} 行" if candidate.duplicate_rows else "")
            + (f"，缺失 {candidate.missing} 行" if candidate.missing else "")
            for candidate in key_candidates
        )
        or "未识别到单字段主键候选；无法确认唯一性，需你告知业务主键或多字段组合"
    )
    range_findings = [
        issue for issue in issues if issue.category in {"逻辑/范围"} and "→" not in issue.field
    ]
    enum_text = (
        "；".join(f"「{issue.field}」{issue.count} 个取值受影响" for issue in enum_issue_fields)
        if enum_issue_fields else "未发现大小写 / 空白 / 全半角造成的枚举变体"
    )
    logic_text = (
        "；".join(f"「{issue.field}」{issue.count} 处（{issue.scope}）" for issue in logic_issues if issue.category == "逻辑/范围")
        or "未发现负数量、比率越界、折扣口径不一或日期倒挂等项"
    )
    validation_items = [
        f"范围校验：已检查 {len(numeric_profiles)} 个数值字段的最小 / 最大值与业务范围；发现需确认项：{len(range_findings)} 项"
        + (("（" + "；".join(f"「{issue.field}」{issue.scope}" for issue in range_findings[:4]) + "）") if range_findings else "。"),
        f"唯一性校验：{uniqueness_text}。",
        f"枚举校验：{enum_text}。",
        f"逻辑一致性校验：{logic_text}。",
        "范围 / 唯一性 / 枚举 / 逻辑校验的详细数量与影响范围见问题清单；所有结论均基于原始上传数据。",
    ]
    sections.append(
        ReportSection(
            key="validate",
            index=6,
            title="数据校验",
            status=data_status,
            items=validation_items,
        )
    )

    # 7. 结构处理
    structure_status = "需确认" if multi_sheet else "正常"
    structure_items = []
    if multi_sheet:
        structure_items.append(
            f"多表合并 / 关联：检测到 {len(file.sheet_names)} 个工作表（{'、'.join(file.sheet_names)}）；当前只分析「{file.active_sheet}」。"
            "合并或关联前需确认主表、关联表、关联键和连接方式（左连接 / 内连接等），本轮不自动关联。"
        )
    else:
        structure_items.append("多表合并 / 关联：仅 1 个工作表，不适用；若后续提供第二张表，可再确认关联键与连接方式。")
    structure_items.extend(
        [
            "排序 / 筛选：可按任意字段排序与筛选；具体排序字段、方向和筛选条件需在操作时确认。",
            f"分组汇总：可用分类字段 {_fmt_field_list(categorical_fields[:6]) if categorical_fields else '无'}，"
            f"数值字段 {_fmt_field_list(numeric_fields[:6]) if numeric_fields else '无'}。",
        ]
    )
    if len(categorical_fields) >= 2 and numeric_fields:
        structure_items.append(
            f"数据透视候选：行 = 「{categorical_fields[0]}」，列 = 「{categorical_fields[1]}」，值 = 「{numeric_fields[0]}」，聚合 = 求和；最终字段由你选择确认。"
        )
    else:
        structure_items.append("数据透视：至少需要 2 个分类字段与 1 个数值字段；当前字段不足，暂不提供默认透视方案。")
    structure_items.append("拆分工作表 / 多表导出：需先确认拆分字段、命名规则和目标工作表数量，未在首轮自动拆分。")
    sections.append(
        ReportSection(
            key="structure",
            index=7,
            title="结构处理",
            status=structure_status,
            items=structure_items,
        )
    )

    # 8. 质量报告
    report_items = [
        f"共 {total_issue_count} 项问题 / 提示：异常 {severity_counts.get('异常', 0)} 项、需确认 {severity_counts.get('需确认', 0)} 项；涉及字段 {len({issue.field for issue in issues})} 个（含整行与隐私提示）。",
        f"问题字段概览：{_fmt_field_list(list(dict.fromkeys(issue.field for issue in issues)), limit=12) if issues else '无'}",
        "完整明细（问题字段、问题数量、影响范围、推荐处理方式、是否需用户确认）见下方问题清单表；每一行都对应原始数据中的实际检查结果。",
        f"推荐处理方式：优先核对异常与重复，再确认缺失 / 异常值 / 格式与枚举策略；隐私字段请先脱敏。",
        "需用户确认项：清洗策略（缺失 / 异常值 / 重复 / 空白字符）、主键口径、单位与换算、业务公式、是否合并枚举变体等；未确认前不会自动执行。",
    ]
    sections.append(
        ReportSection(key="report", index=8, title="质量报告", status=all_status, items=report_items)
    )

    # 9. 原始数据保护
    sections.append(
        ReportSection(
            key="protection",
            index=9,
            title="原始数据保护",
            status="正常",
            items=[
                f"原始数据副本：已保留 {rows:,} 行 × {columns} 列的快照（仅在当前会话内存中）；上传的文件不会被回写或覆盖。",
                "清洗确认：任何清洗、去重、填充、类型转换、计算列或结构处理，都必须在界面上预览规则并由你确认后才应用。",
                "回退机制：清洗操作最多保留最近 8 步撤销；可一键恢复原始数据；原始数据随分析工作簿一并导出。",
                "首轮状态：本报告只做识别与建议，未自动删除、填充、转换或合并任何行 / 列。",
            ],
        )
    )
    return sections


# ---------------------------------------------------------------------------
# 汇总入口
# ---------------------------------------------------------------------------


def build_preflight(df: pd.DataFrame, file: FileInfo) -> PreflightReport:
    """对当前工作表做完整首轮诊断；不修改传入的 DataFrame。"""
    fields = profile_fields(df)
    issues, key_candidates, stats = _check_issues(df, fields)
    sections = _build_sections(file, df, fields, key_candidates, issues, stats)
    preview, masked_fields = shape_preview(df, fields)
    rows, columns = len(df), df.shape[1]
    total_cells = rows * columns if rows else 0
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    summary = QualitySummary(
        rows=rows,
        columns=columns,
        missing_cells=missing_cells,
        missing_rate=round(missing_cells / total_cells * 100, 2) if total_cells else 0.0,
        duplicate_rows=duplicate_rows,
        duplicate_rate=round(duplicate_rows / rows * 100, 2) if rows else 0.0,
        missing_fields=sum(1 for profile in fields if profile.missing > 0),
        outlier_cells=stats["outlier_cells"],
        outlier_fields=stats["outlier_fields"],
        format_issues=stats["format_issues"],
        enum_issues=stats["enum_issues"],
        logic_issues=stats["logic_issues"],
        privacy_fields=sum(1 for profile in fields if profile.sensitive),
        overall_status=overall_status(issues, ignore_privacy=True),
    )
    return PreflightReport(
        file=file,
        fields=fields,
        key_candidates=key_candidates,
        numeric_fields=[profile.name for profile in fields if profile.numeric and not profile.sensitive and not profile.id_like and not profile.key_candidate],
        date_fields=[profile.name for profile in fields if profile.date_like],
        categorical_fields=[profile.name for profile in fields if profile.categorical],
        text_fields=[profile.name for profile in fields if profile.text_like],
        sensitive_fields=[profile.name for profile in fields if profile.sensitive],
        unit_missing_fields=[
            profile.name
            for profile in fields
            if profile.numeric
            and not profile.sensitive
            and not profile.id_like
            and not profile.key_candidate
            and profile.unit == "未标注"
        ],
        numeric_text_fields=[profile.name for profile in fields if profile.numeric_text],
        quality=summary,
        issues=issues,
        sections=sections,
        preview=preview,
        masked_preview_fields=masked_fields,
    )


def section_digest(report: PreflightReport, *, clean_steps: int = 0) -> list[dict[str, str]]:
    """把 9 项预处理报告压缩成一行速览（标题、状态、一句话摘要）。

    细节仍完整保留在 ``report.sections`` 中；这里只做展示层摘要，不产生新结论。
    """
    sections = {section.index: section for section in report.sections}
    quality = report.quality
    file = report.file
    issue_counts = Counter(issue.category for issue in report.issues)
    severity_counts = Counter(issue.severity for issue in report.issues)
    sheets = len(file.sheet_names)
    key_candidate = report.key_candidates[0] if report.key_candidates else None

    if "XLSX" in file.file_type:
        read_summary = f"{file.file_type} · {file.encoding} · {file.delimiter} · {sheets} 个工作表"
    else:
        read_summary = f"{file.file_type} · {file.encoding} · {file.delimiter}"

    field_summary = (
        f"{len(report.fields)} 个字段 · 数值 {len(report.numeric_fields)} · 分类 {len(report.categorical_fields)}"
        f" · 日期 {len(report.date_fields)}"
    )
    if report.sensitive_fields:
        field_summary += f" · 疑似敏感 {len(report.sensitive_fields)}"
    if key_candidate is not None:
        field_summary += f" · 主键候选「{key_candidate.field}」"

    quality_summary = (
        f"缺失 {quality.missing_cells} 格（{quality.missing_rate:.2f}%）"
        f" · 重复 {quality.duplicate_rows} 行 · IQR 异常 {quality.outlier_cells} 格"
    )

    clean_parts: list[str] = []
    if quality.duplicate_rows:
        clean_parts.append(f"去重 {quality.duplicate_rows} 行")
    if quality.missing_fields:
        clean_parts.append(f"缺失 {quality.missing_fields} 字段")
    if quality.outlier_fields:
        clean_parts.append(f"异常值 {quality.outlier_fields} 字段")
    if issue_counts.get("文本格式") or issue_counts.get("枚举不一致"):
        clean_parts.append("文本 / 枚举")
    clean_summary = ("可确认后处理：" + "、".join(clean_parts)) if clean_parts else "未发现需要处理的明显问题"

    transform_parts = [
        f"日期 {len(report.date_fields)}",
        f"文本型数字 {len(report.numeric_text_fields)}",
        f"数值字段 {len(report.numeric_fields)}",
    ]
    transform_summary = " · ".join(transform_parts)
    if report.unit_missing_fields:
        transform_summary += " · 单位待确认"

    if key_candidate is not None:
        validation_summary = f"主键「{key_candidate.field}」唯一率 {key_candidate.unique_ratio:.1f}%"
    else:
        validation_summary = "未识别到单字段主键"
    validation_summary += f" · 逻辑 / 范围问题 {issue_counts.get('逻辑/范围', 0)} 项"

    if sheets > 1:
        structure_summary = f"{sheets} 个工作表 · 多表关联键待确认"
    else:
        structure_summary = "单表 · 支持分组 / 透视 · 多表关联不适用"

    report_summary = (
        f"{len(report.issues)} 项问题 / 提示：异常 {severity_counts.get('异常', 0)}"
        f" · 需确认 {severity_counts.get('需确认', 0)}"
    )

    protection_summary = "原始快照已保留 · 首轮不自动清洗"
    if clean_steps:
        protection_summary += f" · 当前工作数据已手动清洗 {clean_steps} 步"

    summaries = {
        1: read_summary,
        2: field_summary,
        3: quality_summary,
        4: clean_summary,
        5: transform_summary,
        6: validation_summary,
        7: structure_summary,
        8: report_summary,
        9: protection_summary,
    }
    return [
        {
            "index": section.index,
            "title": section.title,
            "status": section.status,
            "summary": summaries.get(section.index, ""),
        }
        for section in report.sections
    ]


def issue_frame(issues: list[QualityIssue]) -> pd.DataFrame:
    """把问题清单转成可展示 / 可导出的表格。"""
    columns = ["级别", "问题类别", "字段", "数量", "影响范围", "推荐处理方式", "需用户确认"]
    if not issues:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(
        [
            {
                "级别": issue.severity,
                "问题类别": issue.category,
                "字段": issue.field,
                "数量": issue.count,
                "影响范围": issue.scope,
                "推荐处理方式": issue.recommendation,
                "需用户确认": "是" if issue.needs_confirmation else "否",
            }
            for issue in issues
        ],
        columns=columns,
    )


def diagnose_quality(df: pd.DataFrame) -> tuple[list[FieldProfile], list[QualityIssue]]:
    """只做字段画像与质量检查（用于清洗后重新检查问题清单）。"""
    fields = profile_fields(df)
    issues, _, _ = _check_issues(df, fields)
    return fields, issues


def mask_sensitive_frame(df: pd.DataFrame, sensitive_fields: list[str]) -> pd.DataFrame:
    """对结果表中的疑似敏感列做脱敏展示/导出。"""
    frame = df.copy(deep=True)
    for column in sensitive_fields:
        if column in frame.columns:
            frame[column] = frame[column].map(lambda value: _mask_value(value, column))
    return frame


def fields_frame(fields: list[FieldProfile]) -> pd.DataFrame:
    """字段识别表。"""
    return pd.DataFrame(
        [
            {
                "字段": profile.name,
                "类型": profile.dtype_label,
                "角色": profile.role,
                "单位": profile.unit,
                "日期格式": profile.date_format or "—",
                "缺失数": profile.missing,
                "缺失率(%)": profile.missing_rate,
                "唯一值数": profile.unique,
                "示例值": profile.sample,
                "敏感": "是" if profile.sensitive else "否",
            }
            for profile in fields
        ],
        columns=["字段", "类型", "角色", "单位", "日期格式", "缺失数", "缺失率(%)", "唯一值数", "示例值", "敏感"],
    )


def sections_frame(sections: list[ReportSection]) -> pd.DataFrame:
    """预处理报告的可导出表格版本。"""
    return pd.DataFrame(
        [
            {
                "序号": section.index,
                "检查项": section.title,
                "状态": section.status,
                "说明": "\n".join(f"{index}. {item}" for index, item in enumerate(section.items, start=1)),
            }
            for section in sections
        ],
        columns=["序号", "检查项", "状态", "说明"],
    )
