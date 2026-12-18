"""候选需求、清洗策略确认与需求执行测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from tableflow.library import scene_by_full_name
from tableflow.preflight import FileInfo
from tableflow.samples import load_sample_data
from tableflow.workflow import (
    DEFAULT_STRATEGY,
    STRATEGY_OPTIONS,
    NeedOption,
    apply_guided_cleaning,
    build_briefing,
    execute_need,
    select_need_for_goal,
)


def make_file(df: pd.DataFrame, filename: str = "demo.csv") -> FileInfo:
    return FileInfo(
        filename=filename,
        file_type="XLSX 工作簿" if filename.endswith(".xlsx") else "CSV 文本",
        encoding="不适用（XLSX 二进制）" if filename.endswith(".xlsx") else "UTF-8",
        delimiter="不适用（XLSX）" if filename.endswith(".xlsx") else "逗号 (,)",
        sheet_names=["数据"],
        active_sheet="数据",
        rows=len(df),
        columns=df.shape[1],
        source_kind="upload",
    )


def briefing_for(df: pd.DataFrame, filename: str = "demo.csv"):
    return build_briefing(df, make_file(df, filename))


def by_mode(briefing, mode: str) -> NeedOption:
    return next(need for need in briefing.needs if need.mode == mode)


def test_sales_briefing_has_ranked_executable_needs_with_button_and_prompt():
    df = load_sample_data("sales")
    briefing = briefing_for(df, "sales_orders.csv")
    assert briefing.scenes[0].full_name == "职场办公 · 销售管理"
    assert 3 <= len(briefing.needs) <= 8
    assert [need.id for need in briefing.needs] == list(range(1, len(briefing.needs) + 1))
    assert len({need.mode for need in briefing.needs}) == len(briefing.needs)
    assert all(need.score >= 0 for need in briefing.needs)
    for need in briefing.needs:
        assert need.button_label.startswith(f"【{need.id}】场景：{need.scene}｜需求：{need.need}｜预期输出：{need.output}")
        assert need.prompt == (
            f"请按“场景：{need.scene}；需求：{need.need}；输出：{need.output}；口径：{need.caliber}”"
            "处理我上传的表格，并先给出预处理与质量报告。"
        )
        assert need.scene.startswith(("个人与家庭生活 · ", "学习与教育 · ", "职场办公 · ", "商业与经营 · ", "社区与公共服务 · ", "数据分析和决策 · "))
        scene_by_full_name(need.scene)
        for field in need.params.get("scope_fields", []):
            assert field in df.columns
    assert {"group_rank", "quality_audit", "summary", "trend"} <= {need.mode for need in briefing.needs}
    quality = by_mode(briefing, "quality_audit")
    assert "仅报告" in quality.caliber or "只报告" in quality.caliber
    group = by_mode(briefing, "group_rank")
    assert group.params["group"] in df.columns
    assert group.params["measure"] in df.columns


def test_sales_briefing_questions_are_limited_and_reference_real_fields():
    df = load_sample_data("sales")
    briefing = briefing_for(df, "sales_orders.csv")
    assert 1 <= len(briefing.questions) <= 3
    text = " ".join(briefing.questions)
    assert "订单编号" in text
    assert "未标注单位" in text
    assert "缺失" in text
    assert "销售数量" in text


def test_hr_goal_matching_only_selects_existing_needs():
    df = load_sample_data("hr")
    briefing = briefing_for(df, "employee_performance.csv")
    assert select_need_for_goal(briefing.needs, "") is None
    assert select_need_for_goal(briefing.needs, "完全不存在的能力") is None
    assert select_need_for_goal(briefing.needs, "按部门排名").mode == "group_rank"
    if any(need.mode == "trend" for need in briefing.needs):
        assert select_need_for_goal(briefing.needs, "按入职日期看月度业绩趋势").mode == "trend"


def test_default_strategy_keeps_data_and_records_decisions():
    df = load_sample_data("sales")
    briefing = briefing_for(df, "sales_orders.csv")
    quality = by_mode(briefing, "quality_audit")
    before = df.copy(deep=True)
    cleaned, decisions = apply_guided_cleaning(df, quality.params["scope_fields"], DEFAULT_STRATEGY)
    pd.testing.assert_frame_equal(df, before)
    pd.testing.assert_frame_equal(cleaned, df.reset_index(drop=True))
    text = "\n".join(decisions)
    assert "未删除" in text
    assert "保留缺失值" in text
    assert "未填充、未删除" in text
    assert "保留异常值" in text


def test_confirmed_strategies_clean_copy_and_leave_source_untouched():
    df = load_sample_data("sales")
    briefing = briefing_for(df, "sales_orders.csv")
    quality = by_mode(briefing, "quality_audit")
    strategy = {
        "duplicates": "first",
        "missing": "mode",
        "outliers": "keep",
        "text": "strip",
    }
    cleaned, decisions = apply_guided_cleaning(df, quality.params["scope_fields"], strategy)
    text = "\n".join(decisions)
    assert len(cleaned) == 62
    assert int(cleaned.duplicated().sum()) == 0
    assert int(cleaned.isna().sum().sum()) == 0
    for column in ("区域", "城市", "产品类别", "销售渠道"):
        values = cleaned[column].dropna().astype(str)
        assert all(value == value.strip() and "  " not in value for value in values)
    assert "删除 2 行重复数据" in text
    assert "众数" in text
    assert "空白" in text
    pd.testing.assert_frame_equal(df, load_sample_data("sales"))


def test_outlier_clip_and_drop_strategies():
    df = load_sample_data("sales")
    briefing = briefing_for(df, "sales_orders.csv")
    quality = by_mode(briefing, "quality_audit")
    clipped, decisions = apply_guided_cleaning(
        df,
        quality.params["scope_fields"],
        {"duplicates": "keep", "missing": "keep", "outliers": "clip", "text": "keep"},
    )
    assert "缩尾" in "\n".join(decisions)
    assert int(clipped["销售额"].isna().sum()) == int(df["销售额"].isna().sum())
    original = df["销售额"].dropna()
    q1, q3 = original.quantile(0.25), original.quantile(0.75)
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    clipped_values = clipped["销售额"].dropna()
    assert clipped_values.min() >= lower - 1e-9
    assert clipped_values.max() <= upper + 1e-9

    dropped, drop_decisions = apply_guided_cleaning(
        df,
        quality.params["scope_fields"],
        {"duplicates": "keep", "missing": "keep", "outliers": "drop", "text": "keep"},
    )
    assert len(dropped) < len(df)
    assert "删除" in "\n".join(drop_decisions) and "异常" in "\n".join(drop_decisions)


def test_invalid_strategy_is_rejected():
    df = load_sample_data("sales")
    with pytest.raises(ValueError, match="不支持的清洗策略"):
        apply_guided_cleaning(df, list(df.columns), {"duplicates": "unknown"})
    with pytest.raises(ValueError):
        apply_guided_cleaning(df, list(df.columns), {"missing": "mean_not_supported"})


def test_execute_every_sales_need_produces_result_issue_list_and_steps():
    df = load_sample_data("sales")
    before = df.copy(deep=True)
    briefing = briefing_for(df, "sales_orders.csv")
    for need in briefing.needs:
        result = execute_need(df, briefing.report, need, DEFAULT_STRATEGY)
        pd.testing.assert_frame_equal(df, before)
        assert result.need is need
        assert result.before_rows == 64 and result.after_rows == 64
        assert result.decisions
        assert result.assumptions
        assert result.steps
        assert list(result.issues.columns) == ["级别", "问题类别", "字段", "数量", "影响范围", "推荐处理方式", "需用户确认"]
        assert result.cleaned_df.equals(df.reset_index(drop=True))
        if need.mode == "quality_audit":
            assert [table.title for table in result.tables] == ["质量检查摘要"]
        else:
            assert result.tables
        if need.mode in {"group_rank", "summary", "trend", "outlier_audit", "pivot"}:
            assert any("【Excel 公式】" in step for step in result.steps)
            assert any("【图表类型】" in step for step in result.steps)
        if need.mode == "group_rank":
            assert any("【数据透视】" in step for step in result.steps)
        if need.mode == "missing_filter":
            assert any("【筛选条件】" in step for step in result.steps)


def test_group_rank_summary_trend_frequency_and_pivot_outputs():
    df = load_sample_data("sales")
    briefing = briefing_for(df, "sales_orders.csv")

    group = execute_need(df, briefing.report, by_mode(briefing, "group_rank"), DEFAULT_STRATEGY)
    group_table = group.tables[0].frame
    assert len(group_table) <= 10
    assert "区域" in group_table.columns
    assert "销售额·求和" in group_table.columns
    assert group_table["销售额·求和"].is_monotonic_decreasing
    assert group_table["记录数"].sum() <= len(df)

    summary = execute_need(df, briefing.report, by_mode(briefing, "summary"), DEFAULT_STRATEGY)
    summary_table = summary.tables[0].frame
    assert "销售额" in summary_table["字段"].tolist()
    assert {"计数", "缺失", "求和", "均值", "中位数", "最小值", "最大值", "标准差"} <= set(summary_table.columns)

    trend = execute_need(df, briefing.report, by_mode(briefing, "trend"), DEFAULT_STRATEGY)
    trend_table = trend.tables[0].frame
    assert list(trend_table.columns) == ["期间", "记录数", "销售额·求和", "销售额·均值"]
    assert trend_table["期间"].is_monotonic_increasing
    assert all(len(str(period)) == 7 for period in trend_table["期间"])

    frequency = execute_need(df, briefing.report, by_mode(briefing, "frequency"), DEFAULT_STRATEGY)
    frequency_table = frequency.tables[0].frame
    assert list(frequency_table.columns) == ["分类值", "频次", "占比(%)"]
    if len(frequency_table) <= 11:
        assert frequency_table["频次"].sum() == len(df)
        assert frequency_table["占比(%)"].sum() == pytest.approx(100.0, abs=0.2)

    pivot = execute_need(df, briefing.report, by_mode(briefing, "pivot"), DEFAULT_STRATEGY)
    pivot_table = pivot.tables[0].frame
    assert "区域" in pivot_table.columns
    assert len(pivot_table) >= 2


def test_quality_audit_after_confirmed_cleaning_rechecks_issues():
    df = load_sample_data("sales")
    briefing = briefing_for(df, "sales_orders.csv")
    quality = by_mode(briefing, "quality_audit")
    strategy = {"duplicates": "first", "missing": "mode", "outliers": "keep", "text": "strip"}
    result = execute_need(df, briefing.report, quality, strategy)
    assert result.after_rows == 62
    assert "重复行" not in set(result.issues["问题类别"])
    assert "缺失值" not in set(result.issues["问题类别"])
    assert "枚举不一致" not in set(result.issues["问题类别"])
    summary = result.tables[0].frame.set_index("检查项")["结果"].to_dict()
    assert summary["数据行数"] == "62"
    assert summary["问题 / 提示总数"] == str(len(result.issues))


def test_minimal_numeric_dataset_includes_profile_and_is_executable():
    df = pd.DataFrame({"数值": [1.0, 2.0, 3.0, 100.0]})
    briefing = briefing_for(df)
    assert 3 <= len(briefing.needs) <= 8
    modes = {need.mode for need in briefing.needs}
    assert "quality_audit" in modes
    assert "field_profile" in modes
    assert 1 <= len(briefing.questions) <= 3
    for need in briefing.needs:
        result = execute_need(df, briefing.report, need, DEFAULT_STRATEGY)
        assert result.issues is not None
        assert result.steps
        if need.mode == "field_profile":
            assert result.tables and "字段" in result.tables[0].frame.columns


def test_duplicate_detail_masks_sensitive_columns():
    df = pd.DataFrame(
        {
            "姓名": ["张三", "张三", "李四", "王五"],
            "备注": ["x", "x", "y", "z"],
        }
    )
    briefing = briefing_for(df)
    duplicate_need = next((need for need in briefing.needs if need.mode == "duplicate_filter"), None)
    assert duplicate_need is not None
    result = execute_need(df, briefing.report, duplicate_need, DEFAULT_STRATEGY)
    frame = result.tables[0].frame
    assert "姓名" in frame.columns
    assert not set(frame["姓名"]).intersection({"张三", "李四", "王五"})
    assert all("**" in str(value) for value in frame["姓名"])


def test_all_sensitive_dataset_still_generates_three_executable_options():
    df = pd.DataFrame({"姓名": ["张三", "李四", "王五", "赵六"]})
    briefing = briefing_for(df, "people.xlsx")
    assert 3 <= len(briefing.needs) <= 8
    assert briefing.report.sensitive_fields == ["姓名"]
    assert all(need.scene for need in briefing.needs)
    for need in briefing.needs:
        result = execute_need(df, briefing.report, need, DEFAULT_STRATEGY)
        assert result.steps
        assert result.cleaned_df.shape == df.shape
