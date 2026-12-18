"""图表构造测试（只检查 Plotly 数据与布局，不依赖浏览器）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tableflow import charts
from tableflow.analysis import category_counts, column_overview


@pytest.fixture()
def chart_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "日期": ["2025-01-03", "2025-01-01", "2025-01-02", "2025-01-01", "2025-01-02", "2025-01-03"],
            "区域": ["华东", "华东", "华北", "华东", "华北", "华北"],
            "类别": ["A", "B", "A", "A", "B", "C"],
            "销售额": [30.0, 10.0, 20.0, 40.0, np.nan, 60.0],
            "数量": [3, 1, 2, 4, 5, 6],
        }
    )


def _empty(fig) -> bool:
    return len(fig.data) == 0 and len(fig.layout.annotations) > 0


class TestBar:
    def test_bar_count_top_n(self, chart_df):
        fig = charts.bar_figure(chart_df, "类别", y=None, top_n=2)
        trace = fig.data[0]
        assert trace.type == "bar"
        assert list(trace.x) == ["A", "B"]
        assert list(trace.y) == [3, 2]
        assert fig.layout.xaxis.title.text == "类别"
        assert fig.layout.yaxis.title.text == "记录数"
        assert fig.layout.showlegend is False

    def test_bar_sum_and_mean(self, chart_df):
        fig = charts.bar_figure(chart_df, "区域", "销售额", agg="sum", top_n=10)
        trace = fig.data[0]
        mapping = dict(zip(trace.x, trace.y))
        assert mapping["华东"] == pytest.approx(80.0)
        assert mapping["华北"] == pytest.approx(80.0)
        assert "求和" in fig.layout.yaxis.title.text
        assert "求和" in trace.hovertemplate

        mean_fig = charts.bar_figure(chart_df, "区域", "销售额", agg="mean")
        mean_map = dict(zip(mean_fig.data[0].x, mean_fig.data[0].y))
        # 华北：20 与 60，NaN 被跳过
        assert mean_map["华北"] == pytest.approx(40.0)
        assert mean_map["华东"] == pytest.approx(80.0 / 3)

    def test_bar_count_with_measure_counts_non_null(self, chart_df):
        fig = charts.bar_figure(chart_df, "区域", "销售额", agg="count")
        mapping = dict(zip(fig.data[0].x, fig.data[0].y))
        assert mapping["华北"] == 2
        assert mapping["华东"] == 3

    def test_bar_missing_values_category_and_empty(self):
        df = pd.DataFrame({"类别": ["A", None, "A"], "值": [1.0, 2.0, 3.0]})
        fig = charts.bar_figure(df, "类别")
        assert set(fig.data[0].x) == {"A", "（空值）"}
        empty_fig = charts.bar_figure(df.iloc[0:0], "类别")
        assert _empty(empty_fig)

    def test_bar_validation(self, chart_df):
        with pytest.raises(ValueError, match="字段"):
            charts.bar_figure(chart_df, "不存在")
        with pytest.raises(ValueError, match="字段"):
            charts.bar_figure(chart_df, "类别", "不存在")
        with pytest.raises(ValueError, match="聚合方式"):
            charts.bar_figure(chart_df, "类别", "销售额", agg="mode")


class TestLine:
    def test_line_aggregates_and_sorts(self, chart_df):
        fig = charts.line_figure(chart_df, "日期", "销售额", agg="sum")
        assert len(fig.data) == 1
        trace = fig.data[0]
        assert trace.type == "scatter"
        assert trace.mode == "lines+markers"
        assert list(trace.x) == ["2025-01-01", "2025-01-02", "2025-01-03"]
        assert list(trace.y) == pytest.approx([50.0, 20.0, 90.0])

    def test_line_with_color_and_mean(self, chart_df):
        fig = charts.line_figure(chart_df, "日期", "销售额", color="区域", agg="mean")
        assert len(fig.data) == 2
        names = {trace.name for trace in fig.data}
        assert names == {"华东", "华北"}
        east = next(trace for trace in fig.data if trace.name == "华东")
        assert list(east.x) == ["2025-01-01", "2025-01-03"]
        assert list(east.y) == pytest.approx([25.0, 30.0])
        north = next(trace for trace in fig.data if trace.name == "华北")
        assert list(north.x) == ["2025-01-02", "2025-01-03"]
        assert list(north.y) == pytest.approx([20.0, 60.0])

    def test_line_count_and_numeric_x(self):
        df = pd.DataFrame({"x": [3, 1, 2, 1], "y": [10, 20, 30, 40], "g": ["a", "a", "b", "a"]})
        fig = charts.line_figure(df, "x", "y", agg="count")
        assert list(fig.data[0].x) == [1, 2, 3]
        assert list(fig.data[0].y) == [2, 1, 1]
        assert "记录数" in fig.layout.yaxis.title.text

    def test_line_empty_and_validation(self, chart_df):
        empty = chart_df.iloc[0:0]
        assert _empty(charts.line_figure(empty, "日期", "销售额"))
        with pytest.raises(ValueError, match="聚合方式"):
            charts.line_figure(chart_df, "日期", "销售额", agg="mode")
        with pytest.raises(ValueError, match="字段"):
            charts.line_figure(chart_df, "日期", "不存在")


class TestScatterHistogramBox:
    def test_scatter_basic_and_sampling(self, chart_df):
        fig = charts.scatter_figure(chart_df, "销售额", "数量")
        assert len(fig.data) == 1
        assert fig.data[0].type == "scatter"
        assert fig.data[0].mode == "markers"
        assert len(fig.data[0].x) == 5  # 销售额缺失的一行被剔除

        big = pd.DataFrame({"x": np.arange(3500, dtype="float64"), "y": np.arange(3500, dtype="float64")})
        big_fig = charts.scatter_figure(big, "x", "y")
        assert len(big_fig.data[0].x) == charts.MAX_SCATTER_POINTS

    def test_scatter_color_and_empty(self, chart_df):
        fig = charts.scatter_figure(chart_df, "销售额", "数量", color="区域")
        assert len(fig.data) == 2
        assert {trace.name for trace in fig.data} == {"华东", "华北"}
        empty = chart_df.iloc[0:0]
        assert _empty(charts.scatter_figure(empty, "销售额", "数量"))
        with pytest.raises(ValueError, match="字段"):
            charts.scatter_figure(chart_df, "销售额", "不存在")

    def test_histogram(self, chart_df):
        fig = charts.histogram_figure(chart_df, "销售额", bins=10)
        assert len(fig.data) == 1
        assert fig.data[0].type == "histogram"
        assert fig.layout.xaxis.title.text == "销售额"
        assert fig.layout.yaxis.title.text == "频次"
        assert fig.data[0].nbinsx == 10

    def test_histogram_color_and_too_many_categories(self):
        df = pd.DataFrame({"值": np.arange(20, dtype="float64"), "组": [f"组{i % 13}" for i in range(20)]})
        fig = charts.histogram_figure(df, "值", bins=5, color="组")
        assert _empty(fig)  # 13 个分类超过 12 个上限
        few = pd.DataFrame({"值": [1.0, 2.0, 3.0, 4.0], "组": ["A", "A", "B", None]})
        fig2 = charts.histogram_figure(few, "值", bins=5, color="组")
        assert len(fig2.data) == 3
        assert "（空值）" in {trace.name for trace in fig2.data}

    def test_box(self, chart_df):
        fig = charts.box_figure(chart_df, "销售额")
        assert len(fig.data) == 1
        assert fig.data[0].type == "box"
        grouped = charts.box_figure(chart_df, "销售额", x="区域")
        assert len(grouped.data) == 2
        assert {trace.name for trace in grouped.data} == {"华东", "华北"}
        empty = chart_df.iloc[0:0]
        assert _empty(charts.box_figure(empty, "销售额"))
        with pytest.raises(ValueError, match="字段"):
            charts.box_figure(chart_df, "销售额", x="不存在")


class TestPieGroupMissingCorrelation:
    def test_pie_top_n_and_other(self, chart_df):
        counts = category_counts(chart_df, "类别")
        fig = charts.pie_figure(counts, top_n=2, hole=0.5)
        trace = fig.data[0]
        assert trace.type == "pie"
        assert trace.hole == 0.5
        assert list(trace.labels) == ["A", "B", "其他（1 类）"]
        assert list(trace.values) == [3, 2, 1]
        assert sum(trace.values) == len(chart_df)
        assert trace.sort is False
        assert _empty(charts.pie_figure(counts.iloc[0:0], top_n=3))
        with pytest.raises(ValueError, match="top_n"):
            charts.pie_figure(counts, top_n=0)

    def test_group_bar_combined_labels(self):
        result = pd.DataFrame(
            {
                "区域": ["华东", "华东", "华北"],
                "产品": ["A", "B", "A"],
                "销售额·求和": [10.0, 30.0, 20.0],
            }
        )
        fig = charts.group_bar_figure(result, ["区域", "产品"], "销售额·求和", top_n=2)
        trace = fig.data[0]
        assert trace.orientation == "h"
        assert list(trace.y) == ["华北 / A", "华东 / B"]  # 反转后最高值在顶部
        assert list(trace.x) == [20.0, 30.0]
        assert trace.marker.color[-1] == charts.AMBER
        assert fig.layout.xaxis.title.text == "销售额·求和"

        single = pd.DataFrame({"区域": ["华东", "华北"], "记录数": [2, 5]})
        fig2 = charts.group_bar_figure(single, ["区域"], "记录数")
        assert list(fig2.data[0].y) == ["华东", "华北"]
        assert list(fig2.data[0].x) == [2, 5]
        assert _empty(charts.group_bar_figure(single.iloc[0:0], ["区域"], "记录数"))
        with pytest.raises(ValueError, match="指标"):
            charts.group_bar_figure(single, ["区域"], "不存在")

    def test_group_bar_missing_group_labels(self):
        result = pd.DataFrame({"区域": ["华东", None], "记录数": [2, 1]})
        fig = charts.group_bar_figure(result, ["区域"], "记录数")
        assert list(fig.data[0].y) == ["（空值）", "华东"]

    def test_missing_figure(self):
        overview = pd.DataFrame(
            {
                "字段": ["a", "b", "c"],
                "缺失数": [0, 3, 1],
                "缺失率(%)": [0.0, 30.0, 10.0],
            }
        )
        fig = charts.missing_figure(overview)
        trace = fig.data[0]
        assert trace.orientation == "h"
        assert list(trace.y) == ["c", "b"]  # 按缺失数升序后横向绘制，缺失最多位于顶部
        assert list(trace.x) == [1, 3]
        assert "缺失率" in trace.hovertemplate
        clean = charts.missing_figure(overview.assign(**{"缺失数": 0}))
        assert _empty(clean)

    def test_correlation_heatmap(self):
        corr = pd.DataFrame(
            {"销售额": [1.0, 0.8], "数量": [0.8, 1.0]},
            index=["销售额", "数量"],
        )
        fig = charts.correlation_heatmap(corr)
        trace = fig.data[0]
        assert trace.type == "heatmap"
        assert trace.zmin == -1 and trace.zmax == 1 and trace.zmid == 0
        assert list(trace.x) == ["销售额", "数量"]
        assert list(trace.text[0]) == ["1.00", "0.80"]

        with_nan = pd.DataFrame(
            {"a": [1.0, np.nan], "b": [np.nan, 1.0]},
            index=["a", "b"],
        )
        nan_fig = charts.correlation_heatmap(with_nan)
        assert nan_fig.data[0].text[0][1] == "—"
        assert _empty(charts.correlation_heatmap(pd.DataFrame()))

    def test_missing_figure_with_real_overview(self, chart_df):
        fig = charts.missing_figure(column_overview(chart_df))
        assert fig.data[0].x.tolist() == [1]
        assert fig.data[0].y.tolist() == ["销售额"]
