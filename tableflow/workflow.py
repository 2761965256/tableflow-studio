"""首轮分析之后的候选需求、清洗策略确认与执行。

所有执行都只作用于本次分析的副本：原始数据与当前工作数据不会被改写。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd
from openpyxl.utils import get_column_letter
from pandas.api import types as ptypes

from .analysis import (
    category_counts,
    group_summary,
    sort_group_result,
    suggest_group_columns,
    suggest_measure_columns,
    summarize_numeric,
    text_columns,
)
from .cleaning import (
    clean_text_columns,
    drop_duplicates,
    drop_missing_rows,
    fill_missing,
)
from .library import SceneMatch, match_scenes, scene_by_full_name
from .preflight import (
    FieldProfile,
    FileInfo,
    PreflightReport,
    QualityIssue,
    build_preflight,
    diagnose_quality,
    fields_frame,
    issue_frame,
    mask_sensitive_frame,
)

# ---------------------------------------------------------------------------
# 清洗策略选项（界面使用同一份文案，避免执行与确认不一致）
# ---------------------------------------------------------------------------

DEFAULT_STRATEGY: dict[str, str] = {
    "duplicates": "keep",
    "missing": "keep",
    "outliers": "keep",
    "text": "keep",
}

STRATEGY_OPTIONS: dict[str, dict[str, str]] = {
    "duplicates": {
        "keep": "保留重复行（仅标记）",
        "first": "删除重复行（保留首次出现）",
        "last": "删除重复行（保留末次出现）",
    },
    "missing": {
        "keep": "保留缺失值（仅标记）",
        "drop": "删除含缺失值的行",
        "median": "数值字段用中位数填充",
        "mode": "用众数填充",
    },
    "outliers": {
        "keep": "保留异常值（仅标记）",
        "clip": "缩尾至 IQR 边界",
        "drop": "删除含异常值的行",
    },
    "text": {
        "keep": "不处理",
        "strip": "清理首尾与连续空白",
    },
}

# ---------------------------------------------------------------------------
# 结果结构
# ---------------------------------------------------------------------------


@dataclass
class NeedOption:
    """一个可执行候选需求。"""

    id: int
    scene: str
    need: str
    output: str
    caliber: str
    mode: str
    params: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    @property
    def button_label(self) -> str:
        return f"【{self.id}】场景：{self.scene}｜需求：{self.need}｜预期输出：{self.output}"

    @property
    def prompt(self) -> str:
        return (
            f"请按“场景：{self.scene}；需求：{self.need}；输出：{self.output}；"
            f"口径：{self.caliber}”处理我上传的表格，并先给出预处理与质量报告。"
        )


@dataclass
class Briefing:
    """上传后的首轮报告 + 场景匹配 + 候选需求 + 澄清问题。"""

    report: PreflightReport
    scenes: list[SceneMatch]
    needs: list[NeedOption]
    questions: list[str]


@dataclass
class ResultTable:
    title: str
    frame: pd.DataFrame
    caption: str = ""


@dataclass
class GuidedResult:
    """用户确认需求与清洗策略后的处理结果。"""

    need: NeedOption
    strategy: dict[str, str]
    decisions: list[str]
    cleaned_df: pd.DataFrame
    tables: list[ResultTable]
    issues: pd.DataFrame
    assumptions: list[str]
    steps: list[str]
    before_rows: int
    after_rows: int


# ---------------------------------------------------------------------------
# 首轮报告与候选需求
# ---------------------------------------------------------------------------


def build_briefing(df: pd.DataFrame, file: FileInfo) -> Briefing:
    """构建首轮五段式所需的数据：预处理报告、场景、需求、澄清问题。"""
    report = build_preflight(df, file)
    scenes = match_scenes(df, limit=3, excluded_fields=report.sensitive_fields)
    needs = build_needs(df, report, scenes)
    questions = build_questions(report, scenes)
    return Briefing(report=report, scenes=scenes, needs=needs, questions=questions)


def _business_scene(scenes: list[SceneMatch], fallback: str) -> str:
    if scenes and scenes[0].scene.category != "数据分析和决策":
        return scenes[0].full_name
    return fallback


def _non_sensitive_field_names(report: PreflightReport) -> list[str]:
    return [profile.name for profile in report.fields if not profile.sensitive]


def _pick_measures(df: pd.DataFrame, report: PreflightReport, limit: int = 6) -> list[str]:
    numeric = set(report.numeric_fields)
    ranked = [field for field in suggest_measure_columns(df, limit=len(numeric) or 1) if field in numeric]
    remaining = [field for field in report.numeric_fields if field not in ranked]
    return (ranked + remaining)[:limit]


def _pick_groups(df: pd.DataFrame, report: PreflightReport, limit: int = 4) -> list[str]:
    categorical = report.categorical_fields
    ranked = [field for field in suggest_group_columns(df, limit=len(categorical) or 1) if field in categorical]
    remaining = [field for field in categorical if field not in ranked]
    return (ranked + remaining)[:limit]


def _pick_dates(report: PreflightReport) -> list[str]:
    sensitive = {profile.name for profile in report.fields if profile.sensitive}
    return [field for field in report.date_fields if field not in sensitive]


def _add_candidate(
    candidates: list[NeedOption],
    *,
    mode: str,
    scene: str,
    need: str,
    output: str,
    caliber: str,
    params: dict[str, Any],
    score: float,
) -> None:
    candidates.append(
        NeedOption(
            id=0,
            scene=scene,
            need=need,
            output=output,
            caliber=caliber,
            mode=mode,
            params=params,
            score=score,
        )
    )


def build_needs(df: pd.DataFrame, report: PreflightReport, scenes: list[SceneMatch]) -> list[NeedOption]:
    """生成 3-8 个按匹配度排序的可执行需求。"""
    top_scene = scenes[0].full_name if scenes else "数据分析和决策 · 分组汇总"
    top_is_business = bool(scenes and scenes[0].scene.category != "数据分析和决策")
    business_scene = _business_scene(scenes, top_scene)
    group_scene = business_scene if top_is_business else "数据分析和决策 · 分组汇总"
    anomaly_scene = "数据分析和决策 · 异常发现"
    trend_scene = "数据分析和决策 · 趋势分析"
    profile_scene = business_scene if top_is_business else "数据分析和决策 · 分组汇总"

    measures = _pick_measures(df, report, limit=6)
    groups = _pick_groups(df, report, limit=4)
    dates = _pick_dates(report)
    non_sensitive = _non_sensitive_field_names(report)
    candidates: list[NeedOption] = []

    # 1) 质量核查：有任何问题都优先展示
    issue_severities = [issue.severity for issue in report.issues if issue.category != "隐私提示"]
    real_issue_count = sum(1 for issue in report.issues if issue.category != "隐私提示")
    quality_score = 86 + (12 if "异常" in issue_severities else (8 if real_issue_count else 3))
    _add_candidate(
        candidates,
        mode="quality_audit",
        scene=anomaly_scene,
        need="核查数据质量问题并生成问题清单",
        output="问题清单 + 处理摘要",
        caliber="按全部非敏感字段检查缺失、重复、IQR 异常、格式 / 枚举 / 逻辑与唯一性问题；只报告或按确认策略处理，不自动清洗",
        params={"scope_fields": non_sensitive},
        score=quality_score,
    )

    # 2) 字段画像：在候选不足时保证至少有 3 个可执行选项，也可作为常规画像
    _add_candidate(
        candidates,
        mode="field_profile",
        scene=profile_scene,
        need="生成字段画像表",
        output="字段画像（类型、角色、单位、缺失率、唯一值、示例）",
        caliber="逐字段统计非空数、缺失率、唯一值与脱敏示例；不改变数据",
        params={"scope_fields": non_sensitive},
        score=57 + (3 if top_is_business else 0),
    )

    # 3) 描述统计
    if measures:
        scope = measures[:6]
        _add_candidate(
            candidates,
            mode="summary",
            scene=group_scene,
            need="对核心数值字段做描述统计",
            output="描述统计表（计数、缺失、求和、均值、中位数、最小值、最大值、标准差）",
            caliber="按字段分别聚合，缺失值不参与求和 / 均值，标准差为样本标准差（ddof=1）；不修改原数据",
            params={
                "fields": scope,
                "metrics": ["计数", "缺失", "求和", "均值", "中位数", "最小值", "最大值", "标准差"],
                "scope_fields": scope,
            },
            score=91 + (4 if top_is_business else 0),
        )

    # 4) 分组排名
    if groups and measures:
        group, measure = groups[0], measures[0]
        _add_candidate(
            candidates,
            mode="group_rank",
            scene=group_scene,
            need=f"按「{group}」汇总「{measure}」并排名",
            output=f"按「{group}」分组的汇总排名表（Top 10）+ 条形图建议",
            caliber=f"按「{measure}」求和降序排名；记录数=组内行数；缺失分组作为独立分组保留（显示为空单元格）；仅展示前 10 组",
            params={
                "group": group,
                "measure": measure,
                "metrics": ["记录数", "求和", "均值"],
                "top_n": 10,
                "scope_fields": [group, measure],
            },
            score=94 + (5 if top_is_business else 0),
        )

    # 5) 归类频次
    if groups:
        field = groups[0]
        _add_candidate(
            candidates,
            mode="frequency",
            scene=group_scene,
            need=f"统计「{field}」的归类频次与占比",
            output="频次与占比表（Top 10 + 其他合并项）",
            caliber=f"按「{field}」取值计数，占比分母为分析副本的全部记录；缺失值统一归为「（空值）」",
            params={"field": field, "top_n": 10, "scope_fields": [field]},
            score=79 + (4 if top_is_business else 0),
        )

    # 6) 趋势
    if dates and measures:
        date_field, measure = dates[0], measures[0]
        _add_candidate(
            candidates,
            mode="trend",
            scene=trend_scene,
            need=f"按「{date_field}」观察「{measure}」的月度趋势",
            output=f"按月汇总的趋势表（记录数、{measure}求和 / 均值）+ 折线图建议",
            caliber="将日期解析为时间后按自然月汇总；无法解析或缺失的日期不参与趋势计算；不修改原数据",
            params={
                "date_field": date_field,
                "measure": measure,
                "period": "month",
                "scope_fields": [date_field, measure],
            },
            score=88 + (4 if top_is_business else 0),
        )

    # 7) 异常检查
    if report.numeric_fields:
        fields = measures[:6] or report.numeric_fields[:6]
        outlier_issues = [issue for issue in report.issues if issue.category == "异常值（IQR）"]
        _add_candidate(
            candidates,
            mode="outlier_audit",
            scene=anomaly_scene,
            need="按 IQR 规则筛查数值异常值",
            output="IQR 边界与异常数量表 + 异常明细（最多 50 行）",
            caliber="IQR 1.5 倍规则：低于 Q1−1.5×IQR 或高于 Q3+1.5×IQR；仅标记，除你确认的缩尾 / 删除策略外不处理",
            params={"fields": fields, "scope_fields": fields},
            score=79 + (8 if outlier_issues else 0),
        )

    # 8) 交叉透视
    if len(groups) >= 2 and measures:
        index, columns, value = groups[0], groups[1], measures[0]
        _add_candidate(
            candidates,
            mode="pivot",
            scene="数据分析和决策 · 分组汇总",
            need=f"按「{index}」×「{columns}」交叉透视「{value}」",
            output=f"行 = {index}、列 = {columns}、值 = {value}（求和）的透视表",
            caliber="对交叉分类求和，缺失分类作为独立类别，空单元格填 0；分类过多时仅纳入金额最高的若干类并注明范围",
            params={
                "index": index,
                "columns": columns,
                "value": value,
                "aggregation": "sum",
                "scope_fields": [index, columns, value],
            },
            score=74 + (4 if top_is_business else 0),
        )

    # 9) 缺失明细
    missing_fields = [
        issue.field
        for issue in report.issues
        if issue.category == "缺失值"
        and issue.field in df.columns
        and issue.field not in report.sensitive_fields
    ]
    if missing_fields:
        _add_candidate(
            candidates,
            mode="missing_filter",
            scene=anomaly_scene,
            need="筛选存在缺失值的明细行",
            output="缺失明细（最多 50 行，仅列相关字段）+ 筛选条件",
            caliber="目标字段中任一为空即命中；不改动数据；敏感字段不纳入筛选范围",
            params={"fields": missing_fields, "limit": 50, "scope_fields": missing_fields},
            score=71,
        )

    # 10) 重复明细
    if report.quality.duplicate_rows:
        _add_candidate(
            candidates,
            mode="duplicate_filter",
            scene=anomaly_scene,
            need="定位完全重复的行",
            output="重复行明细（最多 50 行，敏感列脱敏）+ 去重判定条件",
            caliber="按全部字段判重；只定位不删除；默认脱敏展示敏感列",
            params={"limit": 50, "scope_fields": non_sensitive},
            score=68,
        )

    # 11) 图表建议
    _add_candidate(
        candidates,
        mode="visual_suggestions",
        scene=profile_scene,
        need="生成图表选择建议",
        output="图表建议表（类型、字段、聚合方式、用途）",
        caliber="依据字段类型、基数和可计算性给出建议；只给建议，不修改数据",
        params={"scope_fields": non_sensitive},
        score=62,
    )

    # 排序并限定 3-8 个
    candidates.sort(key=lambda item: (-item.score, item.mode))
    selected = candidates[:8]
    if len(selected) < 3:
        for candidate in candidates:
            if candidate not in selected:
                selected.append(candidate)
            if len(selected) >= 3:
                break
    for index, candidate in enumerate(selected, start=1):
        candidate.id = index
    return selected


_GOAL_KEYWORDS: dict[str, tuple[tuple[str, int], ...]] = {
    "quality_audit": (("质量", 4), ("问题清单", 4), ("质量报告", 4), ("核查", 2), ("检查", 1)),
    "field_profile": (("字段画像", 4), ("画像", 3), ("字段概览", 3), ("字段信息", 3)),
    "summary": (
        ("描述统计", 4), ("统计摘要", 4), ("均值", 3), ("中位数", 3), ("最大值", 3),
        ("最小值", 3), ("标准差", 3), ("求和", 2), ("汇总", 1), ("统计", 2),
    ),
    "group_rank": (("排名", 4), ("分组", 3), ("按区域", 2), ("按地区", 2), ("按部门", 2), ("按类别", 2), ("top", 2), ("Top", 2)),
    "frequency": (("频次", 4), ("占比", 4), ("归类", 3), ("类别分布", 3), ("出现次数", 3)),
    "trend": (("趋势", 4), ("月度", 3), ("按月", 3), ("走势", 3), ("时间变化", 3), ("环比", 2), ("同比", 2)),
    "outlier_audit": (("异常值", 4), ("离群", 4), ("iqr", 4), ("IQR", 4), ("异常检查", 3), ("异常明细", 3), ("异常", 1)),
    "pivot": (("透视", 4), ("交叉", 3), ("行列", 2)),
    "missing_filter": (("缺失明细", 4), ("缺失行", 4), ("缺失值", 2), ("缺失", 1)),
    "duplicate_filter": (("重复行", 4), ("重复明细", 4), ("重复", 2)),
    "visual_suggestions": (("图表", 4), ("可视化", 4), ("画图", 3), ("建议图", 3)),
}


def select_need_for_goal(needs: list[NeedOption], goal: str) -> NeedOption | None:
    """在已有可执行需求中按目标关键词匹配；匹配不到时返回 None，不编造新需求。"""
    text = (goal or "").strip().lower()
    if not text:
        return None
    scored: list[tuple[int, int, NeedOption]] = []
    for need in needs:
        score = 0
        if need.need.lower() in text:
            score += 6
        for keyword, weight in _GOAL_KEYWORDS.get(need.mode, ()):
            if keyword.lower() in text:
                score += weight
        if score:
            scored.append((score, -need.id, need))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored[0][2]


def build_questions(report: PreflightReport, scenes: list[SceneMatch]) -> list[str]:
    """在信息不足处提出 1-3 个澄清问题；不把推测写成事实。"""
    questions: list[str] = []
    specifics = [match for match in scenes if not match.generic]
    if scenes and not specifics:
        questions.append(
            f"未命中业务专属关键词，当前最匹配场景「{scenes[0].full_name}」是按字段结构推荐的；"
            "请确认你的业务目标（如记账、销售、教学、库存或通用分析），以便重新匹配。"
        )

    candidate = report.key_candidates[0] if report.key_candidates else None
    if candidate is not None:
        if candidate.duplicate_rows or candidate.missing:
            questions.append(
                f"「{candidate.field}」拟作为主键候选（唯一率 {candidate.unique_ratio:.1f}%），"
                f"但存在重复 {candidate.duplicate_rows} 行、缺失 {candidate.missing} 行；"
                "请确认它是否为主键，以及重复行应按主键去重还是保留？"
            )
    else:
        questions.append(
            "未识别到明显的单字段主键候选。请确认业务主键是哪个字段，或由哪几个字段组合而成（用于后续去重与唯一性校验）。"
        )

    if report.unit_missing_fields:
        fields = "、".join(f"「{name}」" for name in report.unit_missing_fields[:6])
        if len(report.unit_missing_fields) > 6:
            fields += " 等"
        questions.append(f"以下数值字段未标注单位：{fields}。请确认金额 / 数量单位（如元 / 万元、件 / 箱）以及是否需要换算；本报告不会擅自猜测。")

    date_format_issues = [
        issue
        for issue in report.issues
        if issue.category == "格式不一致" and issue.field in report.date_fields
    ]
    if date_format_issues:
        issue = date_format_issues[0]
        questions.append(f"「{issue.field}」存在多种日期格式（{issue.scope}）。请确认年月日顺序以及统一后的日期格式（默认建议 YYYY-MM-DD）。")

    logic_issues = [
        issue for issue in report.issues if issue.category == "逻辑/范围" and "→" not in issue.field
    ]
    if logic_issues:
        issue = logic_issues[0]
        questions.append(f"「{issue.field}」{issue.scope}。请确认这属于合理业务情况、口径差异还是需要修正？")

    if report.quality.missing_fields and len(questions) < 3:
        missing = "、".join(
            f"「{profile.name}」" for profile in report.fields if profile.missing > 0
        )
        questions.append(
            f"{missing}存在缺失。汇总时会自动排除缺失，分组时缺失作为独立分组保留（分组汇总显示为空单元格，归类频次显示为「（空值）」）；"
            "请确认是否需要按业务常量填充或在后续清洗中删除。"
        )

    if len(questions) < 3 and report.sensitive_fields:
        questions.append(
            "检测到疑似敏感字段："
            + "、".join(f"「{name}」" for name in report.sensitive_fields)
            + "。首轮样例与字段示例已脱敏；请确认在结果表和导出文件中是否也保持脱敏。"
        )

    if not questions:
        questions.append("请确认本次最想解决的问题：汇总统计、分组排名、趋势分析、异常检查还是可视化建议？")
    return questions[:3]


# ---------------------------------------------------------------------------
# 清洗策略执行（独立分析副本）
# ---------------------------------------------------------------------------


def _require_strategy(strategy: dict[str, str] | None) -> dict[str, str]:
    result = dict(DEFAULT_STRATEGY)
    if not strategy:
        return result
    for key in DEFAULT_STRATEGY:
        value = strategy.get(key, "keep")
        if value not in STRATEGY_OPTIONS[key]:
            raise ValueError(f"不支持的清洗策略：{key}={value}")
        result[key] = value
    return result


def _iqr_info(series: pd.Series) -> dict[str, float]:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    info: dict[str, float] = {"count": float(len(valid))}
    if valid.empty:
        return info
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    info.update({"q1": q1, "q3": q3, "iqr": iqr, "min": float(valid.min()), "max": float(valid.max())})
    if iqr > 0:
        info["lower"] = q1 - 1.5 * iqr
        info["upper"] = q3 + 1.5 * iqr
    return info


def _outlier_mask(series: pd.Series) -> tuple[pd.Series, dict[str, float]]:
    info = _iqr_info(series)
    numeric = pd.to_numeric(series, errors="coerce")
    if info.get("iqr", 0.0) <= 0:
        return pd.Series(False, index=series.index), info
    mask = (numeric < info["lower"]) | (numeric > info["upper"])
    return mask.fillna(False), info


def apply_guided_cleaning(
    df: pd.DataFrame,
    scope_fields: Iterable[str],
    strategy: dict[str, str] | None,
) -> tuple[pd.DataFrame, list[str]]:
    """按用户确认的策略在独立副本上清洗；返回 (分析副本, 变更说明)。

    执行顺序固定为：文本空白 → 去重 → 异常值 → 缺失值。
    """
    chosen = _require_strategy(strategy)
    frame = df.copy(deep=True)
    scope = [str(field) for field in dict.fromkeys(scope_fields) if str(field) in frame.columns]
    decisions: list[str] = ["执行顺序：文本空白清理 → 重复行 → 异常值 → 缺失值；仅作用于本次分析副本。"]
    before_rows = len(frame)

    # 1) 文本空白
    if chosen["text"] == "strip":
        text_scope = [field for field in scope if field in text_columns(frame)]
        if text_scope:
            outcome = clean_text_columns(frame, text_scope)
            frame = outcome.df
            decisions.append(f"文本空白：{outcome.message}")
        else:
            decisions.append("文本空白：本次涉及字段中没有文本字段，不适用（未处理）。")
    else:
        decisions.append("文本空白：按你的选择不处理（保留原文本）。")

    # 2) 重复行
    if chosen["duplicates"] in {"first", "last"}:
        outcome = drop_duplicates(frame, None, chosen["duplicates"])
        frame = outcome.df
        decisions.append(f"重复行：{outcome.message}")
    else:
        decisions.append(
            f"重复行：按你的选择保留重复行（仅标记）；当前检测到 {int(frame.duplicated().sum())} 行完全重复，未删除。"
        )

    # 3) 异常值（仅数值字段，IQR 1.5 倍）
    if chosen["outliers"] in {"clip", "drop"}:
        numeric_scope = [
            field
            for field in scope
            if field in frame.columns
            and ptypes.is_numeric_dtype(frame[field].dtype)
            and not ptypes.is_bool_dtype(frame[field].dtype)
        ]
        if not numeric_scope:
            decisions.append("异常值：本次涉及字段中没有数值字段，不适用（未处理）。")
        else:
            if chosen["outliers"] == "clip":
                clipped_cells = 0
                clipped_fields: list[str] = []
                for field in numeric_scope:
                    mask, info = _outlier_mask(frame[field])
                    count = int(mask.sum())
                    if count:
                        numeric = pd.to_numeric(frame[field], errors="coerce")
                        frame[field] = numeric.clip(lower=info["lower"], upper=info["upper"])
                        clipped_cells += count
                        clipped_fields.append(field)
                if clipped_cells:
                    decisions.append(
                        f"异常值：已将 {len(clipped_fields)} 个数值字段的 {clipped_cells} 个 IQR 异常值缩尾至各自 1.5×IQR 边界。"
                    )
                else:
                    decisions.append("异常值：IQR 规则下未检出可缩尾的异常值，未修改数值。")
            else:
                combined = pd.Series(False, index=frame.index)
                outlier_fields: list[str] = []
                for field in numeric_scope:
                    mask, info = _outlier_mask(frame[field])
                    if info.get("iqr", 0.0) > 0 and int(mask.sum()):
                        outlier_fields.append(field)
                    combined = combined | mask
                removed = int(combined.sum())
                if removed:
                    frame = frame.loc[~combined].reset_index(drop=True)
                    decisions.append(
                        f"异常值：已删除 {removed} 行包含 IQR 异常值的记录（涉及字段：{'、'.join(outlier_fields)}）。"
                    )
                else:
                    decisions.append("异常值：IQR 规则下未检出异常值，未删除数据。")
    else:
        decisions.append("异常值：按你的选择保留异常值（仅标记），未缩尾、未删除。")

    # 4) 缺失值
    if chosen["missing"] == "drop":
        if scope:
            outcome = drop_missing_rows(frame, scope)
            frame = outcome.df
            decisions.append(f"缺失值：{outcome.message}")
        else:
            decisions.append("缺失值：本次没有可处理的字段，未删除行。")
    elif chosen["missing"] == "median":
        numeric_scope = [
            field
            for field in scope
            if field in frame.columns
            and ptypes.is_numeric_dtype(frame[field].dtype)
            and not ptypes.is_bool_dtype(frame[field].dtype)
        ]
        if numeric_scope:
            outcome = fill_missing(frame, numeric_scope, "median")
            frame = outcome.df
            decisions.append(f"缺失值（中位数）：{outcome.message}")
        else:
            decisions.append("缺失值（中位数）：本次涉及字段中没有数值字段，不适用（未填充）。")
    elif chosen["missing"] == "mode":
        if scope:
            outcome = fill_missing(frame, scope, "mode")
            frame = outcome.df
            decisions.append(f"缺失值（众数）：{outcome.message}")
        else:
            decisions.append("缺失值（众数）：本次没有可处理的字段，未填充。")
    else:
        decisions.append(
            f"缺失值：按你的选择保留缺失值（仅标记）；当前涉及字段共有 {int(frame[scope].isna().sum().sum()) if scope else 0} 个缺失单元格，未填充、未删除。"
        )

    frame = frame.reset_index(drop=True)
    decisions.append(f"行数变化：{before_rows:,} → {len(frame):,} 行；列数保持 {frame.shape[1]} 列。")
    return frame, decisions


# ---------------------------------------------------------------------------
# 结果构建辅助
# ---------------------------------------------------------------------------


def _find_metric_column(result: pd.DataFrame, measure: str, metric: str) -> str:
    preferred = f"{measure}·{metric}"
    if preferred in result.columns:
        return preferred
    for column in result.columns:
        if str(column).startswith(f"{measure}·") and str(column).endswith(metric):
            return str(column)
    raise ValueError(f"未找到指标列：{metric}")


def _excel_range(df: pd.DataFrame, field_name: str) -> str:
    column = get_column_letter(list(df.columns).index(field_name) + 1)
    last_row = max(len(df) + 1, 2)
    return f"'分析副本'!{column}2:{column}{last_row}"


def _excel_cell(df: pd.DataFrame, field_name: str, row_number: int) -> str:
    column = get_column_letter(list(df.columns).index(field_name) + 1)
    return f"'分析副本'!{column}{row_number}"


def _frequency_result(df: pd.DataFrame, field: str, top_n: int = 10) -> tuple[pd.DataFrame, int]:
    full = category_counts(df, field, top_n=None)
    total_categories = len(full)
    if full.empty:
        return full, 0
    if total_categories <= top_n:
        return full.reset_index(drop=True), total_categories
    top = full.head(top_n).copy()
    rest = full.iloc[top_n:]
    other = pd.DataFrame(
        [
            {
                "分类值": f"其他（剩余 {len(rest)} 类）",
                "频次": int(rest["频次"].sum()),
                "占比(%)": float(rest["占比(%)"].sum()),
            }
        ]
    )
    result = pd.concat([top, other], ignore_index=True)
    return result, total_categories


def _summary_table(df: pd.DataFrame, fields: list[str], metrics: list[str]) -> pd.DataFrame:
    available = [
        field
        for field in fields
        if field in df.columns
        and ptypes.is_numeric_dtype(df[field].dtype)
        and not ptypes.is_bool_dtype(df[field].dtype)
    ]
    if not available:
        return pd.DataFrame(columns=["字段", *metrics])
    return summarize_numeric(df, available, metrics)


def _group_rank_table(df: pd.DataFrame, group: str, measure: str, metrics: list[str], top_n: int) -> tuple[pd.DataFrame, pd.DataFrame, str, int]:
    result = group_summary(df, [group], [measure], metrics)
    sum_column = _find_metric_column(result, measure, "求和")
    display = sort_group_result(result, sum_column, ascending=False, top_n=top_n)
    return result, display, sum_column, len(result)


def _trend_table(df: pd.DataFrame, date_field: str, measure: str) -> tuple[pd.DataFrame, int]:
    parsed = pd.to_datetime(df[date_field], errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_localize(None)
    invalid_dates = int(parsed.isna().sum())
    periods = parsed.dt.strftime("%Y-%m")
    values = pd.to_numeric(df[measure], errors="coerce")
    work = pd.DataFrame({"期间": periods, "值": values, "原始行": range(len(df))})
    work = work.loc[work["期间"].notna()].copy()
    if work.empty:
        return pd.DataFrame(columns=["期间", "记录数", f"{measure}·求和", f"{measure}·均值"]), invalid_dates
    grouped = work.groupby("期间", observed=True).agg(
        记录数=("原始行", "size"),
        求和=("值", "sum"),
        均值=("值", "mean"),
    )
    grouped = grouped.rename(columns={"求和": f"{measure}·求和", "均值": f"{measure}·均值"}).reset_index()
    grouped = grouped.sort_values("期间", kind="mergesort").reset_index(drop=True)
    return grouped, invalid_dates


def _pivot_table(
    df: pd.DataFrame,
    index: str,
    columns: str,
    value: str,
    row_limit: int = 12,
    column_limit: int = 8,
) -> tuple[pd.DataFrame, str]:
    work = df[[index, columns, value]].copy()
    work[index] = work[index].map(lambda item: "（空值）" if pd.isna(item) else str(item))
    work[columns] = work[columns].map(lambda item: "（空值）" if pd.isna(item) else str(item))
    work[value] = pd.to_numeric(work[value], errors="coerce")
    notes: list[str] = []

    row_totals = work.groupby(index, observed=True)[value].sum().nlargest(row_limit)
    col_totals = work.groupby(columns, observed=True)[value].sum().nlargest(column_limit)
    if work[index].nunique(dropna=True) > row_limit:
        work = work.loc[work[index].isin(set(row_totals.index))]
        notes.append(f"行维度仅纳入金额最高的 {row_limit} 类")
    if work[columns].nunique(dropna=True) > column_limit:
        work = work.loc[work[columns].isin(set(col_totals.index))]
        notes.append(f"列维度仅纳入金额最高的 {column_limit} 类")

    if work.empty:
        return pd.DataFrame(), "；".join(notes)
    pivot = pd.crosstab(
        work[index],
        work[columns],
        values=work[value],
        aggfunc="sum",
        margins=True,
        margins_name="总计",
        dropna=False,
    ).fillna(0)
    pivot = pivot.round(2).reset_index()
    return pivot, "；".join(notes)


def _outlier_audit(
    df: pd.DataFrame, fields: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    skipped: list[str] = []
    for field in fields:
        if field not in df.columns:
            continue
        series = pd.to_numeric(df[field], errors="coerce")
        info = _iqr_info(series)
        if info.get("iqr", 0.0) <= 0:
            skipped.append(field)
            rows.append(
                {
                    "字段": field,
                    "Q1": info.get("q1", float("nan")),
                    "Q3": info.get("q3", float("nan")),
                    "IQR": info.get("iqr", float("nan")),
                    "下界": info.get("lower", float("nan")),
                    "上界": info.get("upper", float("nan")),
                    "异常数": 0,
                    "异常率(%)": 0.0,
                    "最小值": info.get("min", float("nan")),
                    "最大值": info.get("max", float("nan")),
                    "说明": "IQR=0，不做异常判断",
                }
            )
            continue
        mask, _ = _outlier_mask(series)
        count = int(mask.sum())
        valid_count = int(series.notna().sum())
        rows.append(
            {
                "字段": field,
                "Q1": info["q1"],
                "Q3": info["q3"],
                "IQR": info["iqr"],
                "下界": info["lower"],
                "上界": info["upper"],
                "异常数": count,
                "异常率(%)": round(count / valid_count * 100, 2) if valid_count else 0.0,
                "最小值": info["min"],
                "最大值": info["max"],
                "说明": "按 IQR 1.5 倍规则标记，未自动处理",
            }
        )
        if count:
            for position in df.index[mask]:
                if len(details) >= 50:
                    break
                value = series.loc[position]
                details.append(
                    {
                        "分析副本行号": int(position) + 2 if isinstance(position, int) else str(position),
                        "字段": field,
                        "取值": float(value) if pd.notna(value) else value,
                        "下界": info["lower"],
                        "上界": info["upper"],
                    }
                )
    summary = pd.DataFrame(rows)
    detail_frame = pd.DataFrame(details).head(50) if details else pd.DataFrame(
        columns=["分析副本行号", "字段", "取值", "下界", "上界"]
    )
    return summary, detail_frame, skipped


def _visual_suggestions(df: pd.DataFrame, report: PreflightReport) -> pd.DataFrame:
    categories = [profile.name for profile in report.fields if profile.categorical]
    numeric = [
        profile.name
        for profile in report.fields
        if profile.numeric and not profile.sensitive and not profile.id_like and not profile.key_candidate
    ]
    dates = _pick_dates(report)
    measures = _pick_measures(df, report, limit=2)
    rows: list[dict[str, str]] = []

    def add(chart: str, x: str, y: str, agg: str, purpose: str) -> None:
        rows.append(
            {
                "序号": str(len(rows) + 1),
                "图表类型": chart,
                "横轴 / 分类": x,
                "纵轴 / 数值": y,
                "聚合方式": agg,
                "分析目的": purpose,
            }
        )

    if categories and measures:
        add("柱状图", categories[0], measures[0], "求和", "比较不同分类的指标高低，可结合排名查看")
    if dates and measures:
        add("折线图", dates[0], measures[0], "求和（按月）", "观察指标随时间的趋势与波动")
    if measures:
        add("直方图", measures[0], measures[0], "不聚合", "查看分布形态、偏态与分箱频次")
        add("箱线图", "不分组" if not categories else categories[0], measures[0], "不聚合", "对比中位数、四分位区间与离群点")
    if categories:
        add("环形图", categories[0], "记录数", "计数", "查看类别占比，类别过多时取 Top N 并合并其他")
    if len(numeric) >= 2:
        add("散点图", measures[0] if measures else numeric[0], numeric[1] if numeric[0] != numeric[1] else numeric[0], "不聚合", "观察两个数值字段的相关性与异常点")
    columns = ["序号", "图表类型", "横轴 / 分类", "纵轴 / 数值", "聚合方式", "分析目的"]
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


def _table_steps(
    analysis: pd.DataFrame,
    need: NeedOption,
    report: PreflightReport,
    *,
    group_top: str | None = None,
    date_invalid: int = 0,
    pivot_note: str = "",
    outlier_skipped: list[str] | None = None,
    pivot_row_label: str | None = None,
    pivot_col_label: str | None = None,
) -> list[str]:
    mode = need.mode
    params = need.params
    steps: list[str] = []
    has_any = bool(len(analysis)) and bool(len(analysis.columns))

    if mode in {"quality_audit", "missing_filter", "duplicate_filter"}:
        fields_with_missing = [
            field for field in params.get("fields", [])
            if field in analysis.columns and analysis[field].isna().any()
        ]
        if mode == "quality_audit":
            fields_with_missing = [
                field for field in analysis.columns if analysis[field].isna().any()
            ]
        if fields_with_missing:
            field = fields_with_missing[0]
            steps.append(f"【Excel 公式】缺失数：「{field}」列可用 `=COUNTBLANK({_excel_range(analysis, field)})`；按空白筛选用自动筛选。")
        key_fields = [profile.name for profile in report.fields if profile.key_candidate]
        if key_fields and report.quality.duplicate_rows:
            field = key_fields[0]
            steps.append(
                f"【Excel 公式】按主键查重（辅助列）：`=COUNTIF({_excel_range(analysis, field)},{_excel_cell(analysis, field, 2)})>1`；"
                "按全部列判重可使用「数据 → 删除重复值」。"
            )
        steps.append(
            "【筛选条件】自动筛选：按列筛选空白，或用主键辅助列筛选 TRUE 查看重复行；不直接删除，先核对业务原因。"
        )
        steps.append("【图表类型】按问题类别的数量绘制条形图，用于展示各类问题数量。")
        steps.append("【数据透视】如需按字段统计缺失数，可做透视：行 = 字段（或问题类别）、值 = 记录数 / 计数。")
    elif mode == "field_profile":
        steps.append("【操作】在 Excel 中选中数据区域 → 数据 → 筛选，查看各列非空与唯一值；本表给出了逐字段画像。")
        steps.append("【筛选条件】按缺失率或敏感列筛选，先确认再处理；敏感字段请勿外发。")
        steps.append("【图表类型】缺失率条形图；分类字段可用环形图查看类别结构。")
    elif mode == "summary":
        for field in params.get("fields", []):
            if field not in analysis.columns:
                continue
            rng = _excel_range(analysis, field)
            steps.append(
                f"【Excel 公式】{field}：`=COUNT({rng})`、`=SUM({rng})`、`=AVERAGE({rng})`、`=MEDIAN({rng})`、`=MIN({rng})`、`=MAX({rng})`；"
                "空值不参与这些计算，填充值会影响均值与中位数。"
            )
        steps.append("【筛选条件】如需排除异常或重复影响，请在清洗策略中先确认；不要在未确认时直接删除行。")
        steps.append("【图表类型】直方图（分布）+ 箱线图（离群点）；不要用饼图展示连续数值。")
    elif mode == "group_rank":
        group = params["group"]
        measure = params["measure"]
        steps.append(
            f"【数据透视】插入数据透视表：行 = 「{group}」，值 = 「{measure}」求和；可再添加计数项。"
            f"按「{measure} 求和」降序并筛选前 10 组。"
        )
        if group_top is not None:
            safe_value = str(group_top).replace('"', '""')
            steps.append(
                f"【Excel 公式】Top 分组「{group_top}」的求和：`=SUMIF({_excel_range(analysis, group)},\"{safe_value}\",{_excel_range(analysis, measure)})`。"
            )
        steps.append("【筛选条件】按求和指标降序，仅显示前 10 个分组；缺失分组（空值）可单独保留或筛除，需确认。")
        steps.append("【图表类型】条形图（横向）展示 Top 分组；不要用折线图展示无序类别。")
    elif mode == "frequency":
        field = params["field"]
        results, _ = _frequency_result(analysis, field, int(params.get("top_n", 10)))
        top_value = str(results.iloc[0]["分类值"]) if len(results) else None
        if top_value is not None:
            safe_value = top_value.replace('"', '""')
            steps.append(
                f"【Excel 公式】「{top_value}」的频次：`=COUNTIF({_excel_range(analysis, field)},\"{safe_value}\")`；"
                f"占比 = 该频次 / `=COUNTA({_excel_range(analysis, field)})`（仅计非空时需另加空值计数）。"
            )
        steps.append(
            f"【数据透视】行 = 「{field}」，值 = 计数；按计数降序并筛选前 10，其他类别可合并为“其他”。"
        )
        steps.append("【筛选条件】无；占比分母为分析副本全部行（含缺失归类的「（空值）」）。")
        steps.append("【图表类型】环形图（类别 ≤ 8）或条形图（类别较多）；缺失值可作为单独类别展示。")
    elif mode == "trend":
        date_field = params["date_field"]
        measure = params["measure"]
        steps.append(
            f"【Excel 公式】新增月份辅助列：`=TEXT({_excel_cell(analysis, date_field, 2)},\"yyyy-mm\")`（向下填充）。"
        )
        steps.append(
            f"【数据透视】插入数据透视表：行 = 月份辅助列，值 = 「{measure}」求和与计数；日期字段的分组也可用年 / 月组合。"
        )
        steps.append(
            f"【筛选条件】若日期无法解析（本次{date_invalid} 行）或被排除，请先核对；按月份升序绘制。"
        )
        steps.append("【图表类型】折线图（时间序列）；如果月份很少可辅以柱状图，不要用饼图。")
    elif mode == "outlier_audit":
        for field in params.get("fields", []):
            if field not in analysis.columns:
                continue
            rng = _excel_range(analysis, field)
            steps.append(
                f"【Excel 公式】{field}：Q1 `=QUARTILE.INC({rng},1)`，Q3 `=QUARTILE.INC({rng},3)`，"
                f"下界 `=Q1-1.5*(Q3-Q1)`，上界 `=Q3+1.5*(Q3-Q1)`；异常值发生在下界以下或上界以上。"
            )
        steps.append("【筛选条件】辅助列标记 `=OR(值<下界, 值>上界)`，筛选 TRUE 复核；只标记，不在未确认时删除或缩尾。")
        steps.append("【图表类型】箱线图展示分布和离群点；异常数量可用条形图按字段对比。")
        if outlier_skipped:
            steps.append(f"【说明】IQR=0、无法按 1.5 倍规则判断的字段：{'、'.join(outlier_skipped)}。")
    elif mode == "pivot":
        index = params["index"]
        columns = params["columns"]
        value = params["value"]
        steps.append(
            f"【数据透视】插入数据透视表：行 = 「{index}」，列 = 「{columns}」，值 = 「{value}」求和；空白单元格显示 0。"
        )
        if pivot_row_label is not None and pivot_col_label is not None:
            safe_row = str(pivot_row_label).replace('"', '""')
            safe_col = str(pivot_col_label).replace('"', '""')
            steps.append(
                f"【Excel 公式】单元格（行「{pivot_row_label}」× 列「{pivot_col_label}」）的求和："
                f"`=SUMIFS({_excel_range(analysis, value)},{_excel_range(analysis, index)},\"{safe_row}\","
                f"{_excel_range(analysis, columns)},\"{safe_col}\")`；其他单元格按同样结构替换行 / 列条件。"
            )
        else:
            steps.append(
                f"【Excel 公式】可用 `=SUMIFS({_excel_range(analysis, value)},{_excel_range(analysis, index)},\"行值\","
                f"{_excel_range(analysis, columns)},\"列值\")` 复现任一交叉单元格；行值 / 列值替换为实际类别。"
            )
        steps.append("【筛选条件】若某类别为“（空值）”，请确认是保留为独立类别还是排除；如规模受限，仅展示金额最高类别。")
        steps.append("【图表类型】堆积柱形图或热力图（行 × 列 × 数值）；按金额排序后展示更易读。")
        if pivot_note:
            steps.append(f"【范围说明】{pivot_note}。")
    elif mode == "visual_suggestions":
        suggestions = _visual_suggestions(analysis, report)
        for _, row in suggestions.iterrows():
            steps.append(
                f"【图表类型】{row['图表类型']}：横轴 / 分类 = 「{row['横轴 / 分类']}」，纵轴 / 数值 = 「{row['纵轴 / 数值']}」，聚合 = {row['聚合方式']}；目的：{row['分析目的']}。"
            )
        steps.append("【操作】可在「可视化」页直接选择相同字段和图表类型；图表只是表达方式，不改变数据。")
    else:
        steps.append("【操作】按结果表字段在 Excel 或本应用中复核；如需进一步处理，请回到首轮分析继续选择。")

    steps.append(
        "【口径】可复现步骤中的公式按本次结果工作簿的「分析副本」工作表编写；"
        "若在你的原文件中操作，请替换工作表名、行号范围，并先按确认的清洗策略筛选 / 去重。"
    )
    if not has_any:
        steps.append("【提示】分析副本当前没有数据行；公式仅作为模板展示，请调整清洗策略后重试。")
    return steps


# ---------------------------------------------------------------------------
# 执行入口
# ---------------------------------------------------------------------------


def _quality_summary_table(df: pd.DataFrame, issues: list[QualityIssue]) -> pd.DataFrame:
    rows = len(df)
    columns = df.shape[1]
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    total_cells = rows * columns if rows else 0
    severity = Counter(issue.severity for issue in issues)
    records = [
        ("数据行数", f"{rows:,}"),
        ("字段数", str(columns)),
        ("缺失单元格", f"{missing_cells:,}"),
        ("缺失率", f"{missing_cells / total_cells * 100:.2f}%" if total_cells else "0.00%"),
        ("重复行", f"{duplicate_rows:,}"),
        ("重复率", f"{duplicate_rows / rows * 100:.2f}%" if rows else "0.00%"),
        ("问题 / 提示总数", f"{len(issues)}"),
        ("其中异常", f"{severity.get('异常', 0)}"),
        ("其中需确认", f"{severity.get('需确认', 0)}"),
    ]
    return pd.DataFrame(records, columns=["检查项", "结果"])


def execute_need(
    df: pd.DataFrame,
    report: PreflightReport,
    need: NeedOption,
    strategy: dict[str, str] | None,
) -> GuidedResult:
    """执行一个已确认的需求；返回结果表、问题清单、口径与可复现步骤。"""
    strategy = _require_strategy(strategy)
    scope = need.params.get("scope_fields") or _non_sensitive_field_names(report)
    analysis, decisions = apply_guided_cleaning(df, scope, strategy)
    before_rows = len(df)
    after_rows = len(analysis)
    profiles, post_issues = diagnose_quality(analysis)
    tables: list[ResultTable] = []
    assumptions: list[str] = [
        "本次分析使用上传数据的独立副本，上传文件与原始数据快照均未被改写。",
        "清洗策略仅作用于本次确认的分析字段；具体规则与行数变化见「清洗变更说明」。",
        "汇总口径：缺失值不参与求和 / 均值 / 中位数；记录数按行计数；分组时缺失值作为独立分组保留（分组汇总显示为空单元格，归类频次显示为「（空值）」）。",
    ]
    if report.sensitive_fields:
        assumptions.append(
            "检测到疑似敏感字段："
            + "、".join(f"「{name}」" for name in report.sensitive_fields)
            + "。首轮样例、字段画像样例与涉及明细的敏感列已脱敏；分享或外发前请再次确认。"
        )
    group_top: str | None = None
    date_invalid = 0
    pivot_note = ""
    pivot_row_label: str | None = None
    pivot_col_label: str | None = None
    outlier_skipped: list[str] = []

    if need.mode == "quality_audit":
        tables.append(
            ResultTable(
                title="质量检查摘要",
                frame=_quality_summary_table(analysis, post_issues),
                caption="摘要按清洗后分析副本重新计算；清洗前的完整问题见首轮预处理报告。",
            )
        )
        assumptions.append("问题清单基于清洗后分析副本重新计算；清洗前的完整问题见首轮预处理报告。")
    elif need.mode == "field_profile":
        tables.append(
            ResultTable(
                title="字段画像表",
                frame=fields_frame(profiles),
                caption="类型、角色、单位、缺失率、唯一值与脱敏示例均来自当前分析副本。",
            )
        )
    elif need.mode == "summary":
        fields = [field for field in need.params.get("fields", []) if field in analysis.columns]
        metrics = list(need.params.get("metrics", []))
        tables.append(
            ResultTable(
                title="描述统计表",
                frame=_summary_table(analysis, fields, metrics),
                caption="计数=非空值个数；缺失=空值个数；标准差为样本标准差（ddof=1）；均值与中位数跳过空值。",
            )
        )
        assumptions.append("标准差为样本标准差（ddof=1）；单条记录时标准差为空。")
    elif need.mode == "group_rank":
        group = need.params["group"]
        measure = need.params["measure"]
        metrics = need.params.get("metrics", ["记录数", "求和", "均值"])
        top_n = int(need.params.get("top_n", 10))
        full, display, sum_column, total_groups = _group_rank_table(analysis, group, measure, metrics, top_n)
        tables.append(
            ResultTable(
                title=f"分组汇总排名（按「{measure}」求和，Top {top_n}）",
                frame=display,
                caption=(
                    f"共 {total_groups} 个分组，当前按「{sum_column}」降序展示前 {min(top_n, len(display))} 组；"
                    "记录数=组内行数；缺失分组作为独立分组保留，显示为空单元格。"
                ),
            )
        )
        if len(display):
            group_top = str(display.iloc[0][group])
            labels = display[group].dropna().astype(str)
            if labels.duplicated().any():
                assumptions.append(
                    f"分组字段「{group}」中存在显示相同但实际取值不同的写法（如首尾空白、大小写或全半角差异），"
                    "因此被拆成多个分组；请先确认枚举统一规则后再合并。"
                )
        assumptions.append("排名按所选指标之和降序；Top N 仅截取展示，不改变统计口径。")
    elif need.mode == "frequency":
        field = need.params["field"]
        top_n = int(need.params.get("top_n", 10))
        result, total_categories = _frequency_result(analysis, field, top_n)
        tables.append(
            ResultTable(
                title=f"「{field}」归类频次与占比",
                frame=result,
                caption=(
                    f"共 {total_categories} 个类别（含缺失归类）；"
                    + (f"展示前 {top_n} 类并将其余合并为“其他”。" if total_categories > top_n else "类别数不超过 10，全部展示。")
                ),
            )
        )
        assumptions.append("占比分母为分析副本全部记录数；Top N 之后的类别合并为“其他”，其频次与占比为剩余类别合计。")
    elif need.mode == "trend":
        date_field = need.params["date_field"]
        measure = need.params["measure"]
        result, date_invalid = _trend_table(analysis, date_field, measure)
        tables.append(
            ResultTable(
                title=f"「{measure}」月度趋势",
                frame=result,
                caption=(
                    f"按自然月汇总「{measure}」；记录数为有可解析日期的行数；"
                    f"{date_invalid} 行日期缺失或无法解析，未参与趋势计算。"
                ),
            )
        )
        assumptions.append(f"日期字段「{date_field}」无法解析或缺失的 {date_invalid} 行已从趋势中排除；如需保留请先确认日期格式。")
        assumptions.append("趋势表中的求和按非空数值聚合，均值为该月非空值的均值。")
    elif need.mode == "outlier_audit":
        fields = [field for field in need.params.get("fields", []) if field in analysis.columns]
        summary, details, skipped = _outlier_audit(analysis, fields)
        outlier_skipped = skipped
        tables.append(
            ResultTable(
                title="IQR 异常值检查",
                frame=summary,
                caption="Q1 / Q3 为 25% / 75% 分位数；异常率以该字段非空值为分母；异常值仅标记，不自动删除或缩尾。",
            )
        )
        tables.append(
            ResultTable(
                title="异常值明细（最多 50 行）",
                frame=details,
                caption="行号为分析副本中的 Excel 行号（表头为第 1 行）；仅列出数值异常，不代表一定错误。",
            )
        )
        if skipped:
            assumptions.append(f"IQR=0、无法按 1.5 倍规则判断的字段：{'、'.join(skipped)}。")
        assumptions.append("IQR 规则只用于筛查潜在异常，必须结合业务含义确认；不自动删除或缩尾。")
    elif need.mode == "pivot":
        index = need.params["index"]
        columns = need.params["columns"]
        value = need.params["value"]
        pivot, pivot_note = _pivot_table(analysis, index, columns, value)
        if len(pivot) > 0 and len(pivot.columns) > 1:
            pivot_row_label = str(pivot.iloc[0, 0])
            pivot_col_label = str(pivot.columns[1])
        tables.append(
            ResultTable(
                title=f"「{index}」×「{columns}」交叉透视（{value} 求和）",
                frame=pivot,
                caption=(
                    "交叉分类求和；缺失分类作为「（空值）」；空单元格显示 0；总计行 / 列为当前纳入范围的合计。"
                    + (f" 范围限制：{pivot_note}。" if pivot_note else "")
                ),
            )
        )
        if pivot_note:
            assumptions.append(f"透视范围限制：{pivot_note}；因此总计只代表纳入范围。")
        assumptions.append("透视表将缺失分类作为独立类别，空单元格填 0；如需排除缺失分组，请先确认。")
    elif need.mode == "missing_filter":
        fields = [field for field in need.params.get("fields", []) if field in analysis.columns]
        limit = int(need.params.get("limit", 50))
        mask = analysis[fields].isna().any(axis=1) if fields else pd.Series(False, index=analysis.index)
        hit = analysis.loc[mask, fields].copy()
        hit.insert(0, "分析副本行号", (hit.index + 2).astype(int))
        hit = hit.head(limit).reset_index(drop=True)
        tables.append(
            ResultTable(
                title="存在缺失值的明细行（最多 50 行）",
                frame=hit,
                caption="仅列出目标字段；任一目标字段为空即命中；行号为分析副本中的 Excel 行号（表头为第 1 行）。",
            )
        )
        assumptions.append(f"筛选条件：{'、'.join(fields) or '无'} 中任一为空；最多展示 {limit} 行；不修改数据。")
    elif need.mode == "duplicate_filter":
        limit = int(need.params.get("limit", 50))
        duplicate_mask = analysis.duplicated(keep=False)
        hit = analysis.loc[duplicate_mask].copy()
        hit = mask_sensitive_frame(hit, report.sensitive_fields)
        hit.insert(0, "分析副本行号", (hit.index + 2).astype(int))
        hit = hit.head(limit).reset_index(drop=True)
        tables.append(
            ResultTable(
                title="完全重复的行（最多 50 行）",
                frame=hit,
                caption="按全部字段判重（首次出现与后续重复均列出）；疑似敏感列已脱敏；只定位不删除。",
            )
        )
        assumptions.append(f"重复判定：按全部字段完全相同；最多展示 {limit} 行；敏感列已脱敏；不修改数据。")
    elif need.mode == "visual_suggestions":
        suggestions = _visual_suggestions(analysis, report)
        tables.append(
            ResultTable(
                title="图表建议",
                frame=suggestions,
                caption="图表类型与字段来自当前可用字段；建议在「可视化」页选择相同配置实际绘制。",
            )
        )
        assumptions.append("图表建议只依据字段类型与基数，不代表业务因果关系；实际绘图前可确认字段口径。")
    else:
        raise ValueError(f"不支持的需求类型：{need.mode}")

    issues = issue_frame(post_issues)
    assumptions.append(
        "可复现步骤中的 Excel 公式按结果工作簿的「分析副本」工作表编写；结果工作簿包含清洗后分析副本、结果表、问题清单与清洗变更，不包含对原文件的修改。"
    )
    if after_rows == 0:
        assumptions.append("分析副本没有数据行；结果表为空，公式仅作为模板参考。")
    steps = _table_steps(
        analysis,
        need,
        report,
        group_top=group_top,
        date_invalid=date_invalid,
        pivot_note=pivot_note,
        outlier_skipped=outlier_skipped,
        pivot_row_label=pivot_row_label,
        pivot_col_label=pivot_col_label,
    )
    return GuidedResult(
        need=need,
        strategy=strategy,
        decisions=decisions,
        cleaned_df=analysis,
        tables=tables,
        issues=issues,
        assumptions=assumptions,
        steps=steps,
        before_rows=before_rows,
        after_rows=after_rows,
    )
