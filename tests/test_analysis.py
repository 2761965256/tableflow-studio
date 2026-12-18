"""统计、分组、归类与字段体检测试。"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pandas.api import types as ptypes

from tableflow.analysis import (
    DEFAULT_SUMMARY_METRICS,
    SUMMARY_METRICS,
    category_counts,
    column_overview,
    correlation_matrix,
    datetime_columns,
    dtype_label,
    group_summary,
    non_numeric_columns,
    numeric_columns,
    quality_notes,
    sort_group_result,
    suggest_group_columns,
    suggest_measure_columns,
    suggested_group_sort_column,
    summarize_numeric,
    text_columns,
)


@pytest.fixture()
def sales_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "区域": ["华东", "华东", "华北", "华北", None],
            "产品": ["A", "B", "A", "A", "B"],
            "销售额": [100.0, 200.0, 300.0, np.nan, 400.0],
            "利润": [10.0, 20.0, 30.0, 40.0, np.nan],
            "数量": [1, 2, 3, 4, 5],
            "日期": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"]),
            "备注": ["x", "y", "z", "w", None],
        }
    )


class TestColumnTypes:
    def test_column_groups(self, sales_df):
        assert numeric_columns(sales_df) == ["销售额", "利润", "数量"]
        assert datetime_columns(sales_df) == ["日期"]
        assert non_numeric_columns(sales_df) == ["区域", "产品", "日期", "备注"]
        assert text_columns(sales_df) == ["区域", "产品", "备注"]

    def test_bool_is_not_numeric(self):
        df = pd.DataFrame({"ok": [True, False], "flag": pd.Series([True, None], dtype="boolean"), "x": [1, 2]})
        assert numeric_columns(df) == ["x"]
        assert text_columns(df) == []
        assert dtype_label(df["ok"]) == "布尔"
        assert dtype_label(df["flag"]) == "布尔"
        assert dtype_label(df["x"]) == "整数"

    def test_dtype_labels(self):
        assert dtype_label(pd.Series([1, 2])) == "整数"
        assert dtype_label(pd.Series([1.5, 2.5])) == "小数"
        assert dtype_label(pd.Series(pd.to_datetime(["2025-01-01"]))) == "日期时间"
        assert dtype_label(pd.Series(["a", "b"])) == "文本"
        assert dtype_label(pd.Series([1, None], dtype="Int64")) == "整数"

    def test_empty_frame(self):
        empty = pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="object")})
        assert numeric_columns(empty) == ["a"]
        assert text_columns(empty) == ["b"]
        assert len(column_overview(empty)) == 2


class TestOverviewAndQuality:
    def test_column_overview(self, sales_df):
        overview = column_overview(sales_df)
        assert list(overview.columns) == ["字段", "类型", "非空数", "缺失数", "缺失率(%)", "唯一值数", "示例值"]
        assert len(overview) == len(sales_df.columns)
        row = overview.set_index("字段").loc["销售额"]
        assert row["类型"] == "小数"
        assert row["非空数"] == 4
        assert row["缺失数"] == 1
        assert row["缺失率(%)"] == 20.0
        assert row["唯一值数"] == 4
        assert row["示例值"] == "100.0"
        region = overview.set_index("字段").loc["区域"]
        assert region["类型"] == "文本"
        assert region["缺失数"] == 1
        assert region["示例值"] == "华东"

    def test_quality_notes_warnings_and_success(self, sales_df):
        notes = quality_notes(sales_df)
        levels = [level for level, _ in notes]
        assert all(level == "warning" for level in levels)
        joined = " ".join(message for _, message in notes)
        assert "4 个字段存在缺失值，共 4 个单元格" in joined
        assert "无法区分" not in joined  # 产品列有两个取值，不是常量列
        clean = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        clean_notes = quality_notes(clean)
        assert clean_notes[0][0] == "success"
        assert "未发现重复行" in clean_notes[0][1]

    def test_quality_notes_duplicates_constant_severe(self):
        df = pd.DataFrame(
            {
                "a": ["x", "x", "y", "y"],
                "常量": [1, 1, 1, 1],
                "大量缺失": [None, None, None, 1.0],
            }
        )
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        notes = quality_notes(df)
        joined = " ".join(message for _, message in notes)
        assert "完全重复" in joined
        assert "缺失率达到 50% 及以上" in joined
        assert "「常量」、「大量缺失」只有一个取值" in joined

    def test_quality_notes_empty(self):
        notes = quality_notes(pd.DataFrame({"a": pd.Series(dtype="float64")}))
        assert notes[0][0] == "warning"
        assert "没有数据行" in notes[0][1]


class TestSummary:
    def test_summarize_all_metrics(self, sales_df):
        metrics = list(SUMMARY_METRICS)
        summary = summarize_numeric(sales_df, ["销售额", "数量"], metrics)
        assert list(summary.columns) == ["字段", *metrics]
        assert list(summary["字段"]) == ["销售额", "数量"]

        sales = summary.set_index("字段").loc["销售额"]
        assert sales["计数"] == 4
        assert sales["缺失"] == 1
        assert sales["唯一值"] == 4
        assert sales["求和"] == 1000.0
        assert sales["均值"] == 250.0
        assert sales["中位数"] == 250.0
        assert sales["最小值"] == 100.0
        assert sales["最大值"] == 400.0
        assert sales["标准差"] == pytest.approx(129.09944487358055)
        assert sales["25%分位"] == 175.0
        assert sales["75%分位"] == 325.0

        quantity = summary.set_index("字段").loc["数量"]
        assert quantity["计数"] == 5
        assert quantity["缺失"] == 0
        assert quantity["求和"] == 15.0
        assert quantity["均值"] == 3.0
        assert quantity["中位数"] == 3.0
        assert quantity["最小值"] == 1.0
        assert quantity["最大值"] == 5.0
        assert quantity["标准差"] == pytest.approx(math.sqrt(2.5))
        assert quantity["25%分位"] == 2.0
        assert quantity["75%分位"] == 4.0

    def test_default_metrics_and_subset_order(self, sales_df):
        summary = summarize_numeric(sales_df, ["数量"], DEFAULT_SUMMARY_METRICS)
        assert list(summary.columns) == ["字段", *DEFAULT_SUMMARY_METRICS]
        subset = summarize_numeric(sales_df, ["数量"], ["最大值", "均值", "最大值"])
        assert list(subset.columns) == ["字段", "最大值", "均值"]
        assert subset.loc[0, "最大值"] == 5.0

    def test_summary_all_missing_column(self):
        df = pd.DataFrame({"a": [np.nan, np.nan]})
        summary = summarize_numeric(df, ["a"], list(SUMMARY_METRICS)).iloc[0]
        assert summary["计数"] == 0
        assert summary["缺失"] == 2
        assert summary["唯一值"] == 0
        assert summary["求和"] == 0.0
        for metric in ["均值", "中位数", "最小值", "最大值", "标准差", "25%分位", "75%分位"]:
            assert pd.isna(summary[metric])

    def test_summary_validation(self, sales_df):
        with pytest.raises(ValueError, match="请至少选择一个数值字段"):
            summarize_numeric(sales_df, [], ["求和"])
        with pytest.raises(ValueError, match="请至少选择一个统计指标"):
            summarize_numeric(sales_df, ["销售额"], [])
        with pytest.raises(ValueError, match="不支持的统计指标"):
            summarize_numeric(sales_df, ["销售额"], ["方差"])
        with pytest.raises(ValueError, match="不是数值类型"):
            summarize_numeric(sales_df, ["区域"], ["求和"])
        with pytest.raises(ValueError, match="字段「不存在」不存在"):
            summarize_numeric(sales_df, ["不存在"], ["求和"])

    def test_correlation_matrix(self, sales_df):
        corr = correlation_matrix(sales_df, ["销售额", "数量", "利润", "区域"])
        assert list(corr.columns) == ["销售额", "数量", "利润"]
        assert corr.shape == (3, 3)
        assert corr.loc["销售额", "销售额"] == pytest.approx(1.0)
        assert corr.loc["销售额", "数量"] == pytest.approx(sales_df[["销售额", "数量"]].corr().iloc[0, 1])
        assert corr.loc["数量", "销售额"] == pytest.approx(corr.loc["销售额", "数量"])
        single = correlation_matrix(sales_df, ["销售额", "区域"])
        assert single.shape[0] < 2


class TestSuggestions:
    def test_suggest_group_columns_skips_ids_and_dates(self):
        df = pd.DataFrame(
            {
                "订单编号": [f"SO-{i}" for i in range(10)],
                "订单日期": pd.date_range("2025-01-01", periods=10),
                "区域": ["华东", "华北"] * 5,
                "城市": [f"城市{i % 4}" for i in range(10)],
                "产品类别": ["A", "B", "C"] * 3 + ["A"],
                "产品名称": [f"产品{i}" for i in range(10)],
                "销售渠道": ["线上", "线下"] * 5,
                "是否退货": ["否"] * 8 + ["是"] * 2,
            }
        )
        assert suggest_group_columns(df) == ["区域"]
        assert suggest_group_columns(df, limit=2) == ["区域", "城市"]
        assert suggest_group_columns(pd.DataFrame()) == []
        assert suggest_group_columns(df, limit=0) == []

    def test_suggest_group_columns_hr(self):
        df = pd.DataFrame(
            {
                "员工编号": [f"E{i}" for i in range(6)],
                "姓名": list("甲乙丙丁戊己"),
                "部门": ["销售部", "技术部"] * 3,
                "职级": ["初级", "中级", "高级"] * 2,
                "入职日期": [f"2023-01-0{i}" for i in range(1, 7)],
                "是否晋升": ["否", "是"] * 3,
            }
        )
        assert suggest_group_columns(df) == ["部门"]

    def test_suggest_group_columns_numeric_only(self):
        df = pd.DataFrame({"等级": [1, 2, 1, 2], "分数": [10, 20, 30, 40]})
        assert suggest_group_columns(df) == ["等级"]

    def test_suggest_measure_columns_sales_and_hr(self):
        sales = pd.DataFrame({column: [1.0, 2.0] for column in ["销售数量", "单价", "折扣", "销售额", "利润", "客户满意度"]})
        assert suggest_measure_columns(sales) == ["销售额", "利润"]
        assert suggest_measure_columns(sales, limit=1) == ["销售额"]
        hr = pd.DataFrame({column: [1.0, 2.0] for column in ["月度业绩", "客户数", "完成率(%)", "绩效评分"]})
        assert suggest_measure_columns(hr) == ["月度业绩", "完成率(%)"]
        only_price = pd.DataFrame({"单价": [1.0, 2.0], "折扣": [0.1, 0.2]})
        assert suggest_measure_columns(only_price) == ["单价", "折扣"]
        assert suggest_measure_columns(pd.DataFrame()) == []
        assert suggest_measure_columns(sales, limit=0) == []


class TestGroupSummary:
    def test_group_summary_basic(self, sales_df):
        result = group_summary(
            sales_df,
            ["区域"],
            ["销售额", "利润"],
            ["记录数", "求和", "均值"],
        )
        assert list(result.columns) == [
            "区域",
            "记录数",
            "销售额·求和",
            "利润·求和",
            "销售额·均值",
            "利润·均值",
        ]
        indexed = result.set_index("区域")
        east = indexed.loc["华东"]
        assert east["记录数"] == 2
        assert east["销售额·求和"] == 300.0
        assert east["利润·求和"] == 30.0
        assert east["销售额·均值"] == 150.0
        assert east["利润·均值"] == 15.0
        north = indexed.loc["华北"]
        assert north["记录数"] == 2
        assert north["销售额·求和"] == 300.0
        assert north["利润·求和"] == 70.0
        missing = indexed.loc[indexed.index.isna()].iloc[0]
        assert missing["记录数"] == 1
        assert missing["销售额·求和"] == 400.0
        assert missing["利润·求和"] == 0.0
        assert pd.isna(missing["利润·均值"])

    def test_group_summary_multiple_groups_and_metrics(self, sales_df):
        result = group_summary(
            sales_df,
            ["区域", "产品"],
            ["销售额"],
            ["记录数", "最大值", "最小值", "去重计数", "标准差"],
        )
        assert list(result.columns) == ["区域", "产品", "记录数", "销售额·最大值", "销售额·最小值", "销售额·去重计数", "销售额·标准差"]
        assert len(result) == 4
        row = result[(result["区域"] == "华北") & (result["产品"] == "A")].iloc[0]
        assert row["记录数"] == 2
        assert row["销售额·最大值"] == 300.0
        assert row["销售额·最小值"] == 300.0
        assert row["销售额·去重计数"] == 1
        assert pd.isna(row["销售额·标准差"])

    def test_group_summary_count_only(self, sales_df):
        result = group_summary(sales_df, ["区域"], [], ["记录数"])
        assert list(result.columns) == ["区域", "记录数"]
        assert result["记录数"].sum() == len(sales_df)

    def test_group_summary_empty_frame(self, sales_df):
        empty = sales_df.iloc[0:0]
        result = group_summary(empty, ["区域"], ["销售额"], ["记录数", "求和"])
        assert result.empty
        assert list(result.columns) == ["区域", "记录数", "销售额·求和"]

    def test_group_summary_name_collisions(self):
        df = pd.DataFrame({"记录数": ["A", "A", "B"], "值": [1, 2, 3]})
        result = group_summary(df, ["记录数"], ["值"], ["记录数", "求和"])
        assert list(result.columns) == ["记录数", "记录数_2", "值·求和"]
        assert result["记录数_2"].tolist() == [2, 1]
        assert result["值·求和"].tolist() == [3, 3]

        collision = pd.DataFrame({"值·求和": ["A", "B"], "值": [1, 2]})
        result2 = group_summary(collision, ["值·求和"], ["值"], ["记录数", "求和"])
        assert list(result2.columns) == ["值·求和", "记录数", "值·求和_2"]
        assert result2["值·求和_2"].tolist() == [1, 2]

    def test_group_summary_validation(self, sales_df):
        with pytest.raises(ValueError, match="请至少选择一个分组字段"):
            group_summary(sales_df, [], ["销售额"], ["记录数"])
        with pytest.raises(ValueError, match="请至少选择一个统计指标"):
            group_summary(sales_df, ["区域"], ["销售额"], [])
        with pytest.raises(ValueError, match="只能计算「记录数」"):
            group_summary(sales_df, ["区域"], [], ["记录数", "求和"])
        with pytest.raises(ValueError, match="不是数值类型"):
            group_summary(sales_df, ["区域"], ["产品"], ["求和"])
        with pytest.raises(ValueError, match="分组字段"):
            group_summary(sales_df, ["不存在"], ["销售额"], ["求和"])
        with pytest.raises(ValueError, match="数值字段"):
            group_summary(sales_df, ["区域"], ["不存在"], ["求和"])
        with pytest.raises(ValueError, match="不支持的分组指标"):
            group_summary(sales_df, ["区域"], ["销售额"], ["方差"])

    def test_sort_group_result(self, sales_df):
        result = group_summary(sales_df, ["区域"], ["销售额"], ["记录数", "求和"])
        sorted_desc = sort_group_result(result, "销售额·求和", ascending=False)
        assert sorted_desc["销售额·求和"].tolist() == [400.0, 300.0, 300.0]
        assert pd.isna(sorted_desc.loc[0, "区域"])
        top2 = sort_group_result(result, "销售额·求和", ascending=False, top_n=2)
        assert len(top2) == 2
        ascending = sort_group_result(result, "记录数", ascending=True)
        assert ascending["记录数"].tolist() == [1, 2, 2]
        with pytest.raises(ValueError, match="不在分组结果中"):
            sort_group_result(result, "不存在")
        assert suggested_group_sort_column(result, ["区域"]) == "记录数"
        no_count = result.drop(columns=["记录数"])
        assert suggested_group_sort_column(no_count, ["区域"]) == "销售额·求和"


class TestCategoryCounts:
    def test_basic_counts_with_missing(self, sales_df):
        freq = category_counts(sales_df, "区域")
        assert list(freq.columns) == ["分类值", "频次", "占比(%)"]
        mapping = freq.set_index("分类值")["频次"].to_dict()
        assert mapping == {"华东": 2, "华北": 2, "（空值）": 1}
        shares = freq.set_index("分类值")["占比(%)"].to_dict()
        assert shares["华东"] == 40.0
        assert shares["（空值）"] == 20.0
        assert shares["华东"] + shares["华北"] + shares["（空值）"] == pytest.approx(100.0)

    def test_top_n_keeps_original_share_denominator(self, sales_df):
        freq = category_counts(sales_df, "区域", top_n=1)
        assert len(freq) == 1
        assert freq.loc[0, "频次"] == 2
        assert freq.loc[0, "占比(%)"] == 40.0
        top_large = category_counts(sales_df, "区域", top_n=50)
        assert len(top_large) == 3

    def test_numeric_categories_are_strings(self, sales_df):
        freq = category_counts(sales_df, "数量")
        assert set(freq["分类值"]) == {"1", "2", "3", "4", "5"}
        assert freq["频次"].sum() == 5
        assert freq["占比(%)"].sum() == pytest.approx(100.0)

    def test_all_missing_column(self):
        df = pd.DataFrame({"a": [None, None, None]})
        freq = category_counts(df, "a")
        assert freq.to_dict("records") == [{"分类值": "（空值）", "频次": 3, "占比(%)": 100.0}]

    def test_empty_and_invalid(self, sales_df):
        empty = category_counts(sales_df.iloc[0:0], "区域")
        assert empty.empty
        assert list(empty.columns) == ["分类值", "频次", "占比(%)"]
        with pytest.raises(ValueError, match="字段「不存在」不存在"):
            category_counts(sales_df, "不存在")
