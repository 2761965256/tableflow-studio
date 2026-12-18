"""Plotly 图表构造。

图表统一采用浅色背景、圆角感留白与一致的品牌色板；所有函数只依赖 DataFrame，
不触碰 Streamlit，便于单独测试。
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pandas.api import types as ptypes

# 02 紫色为主色，搭配 01 的薄荷、雾蓝与蜜桃、淡紫等清爽辅助色
PALETTE = [
    "#6C5CE7",
    "#3FBFA7",
    "#5F9BFF",
    "#F29C6B",
    "#9B8AFB",
    "#F277A8",
    "#38BDF8",
    "#F6B85A",
    "#8AA1BA",
    "#C4B5FD",
]
PRIMARY = "#6C5CE7"
AMBER = "#F59E0B"
# 兼容旧代码中的命名：主色现在统一为紫色。
LEMON = PRIMARY
INDIGO = PRIMARY
FONT_FAMILY = "Inter, 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"
MAX_SCATTER_POINTS = 3000
MAX_LINE_POINTS = 3000
MAX_HISTOGRAM_CATEGORIES = 12

AGG_LABELS = {"sum": "求和", "mean": "均值", "count": "非空计数", "median": "中位数"}


def _apply_base_layout(fig: go.Figure, *, height: int = 420, showlegend: bool | None = None) -> go.Figure:
    has_legend = bool(fig.data and any(getattr(trace, "showlegend", True) and getattr(trace, "name", None) for trace in fig.data))
    legend_visible = has_legend if showlegend is None else showlegend
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=14, t=46 if legend_visible else 18, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE,
        font=dict(family=FONT_FAMILY, size=13, color="#334155"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E2E8F0", font=dict(size=12, color="#1E293B")),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title=None,
            font=dict(size=12),
        ),
        showlegend=legend_visible,
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#E2E8F0",
        ticks="outside",
        tickcolor="#CBD5E1",
        title_font=dict(size=12),
        tickfont=dict(size=12),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#EEF2F7",
        zerolinecolor="#E2E8F0",
        title_font=dict(size=12),
        tickfont=dict(size=12),
        automargin=True,
    )
    return fig


def _display_label(value: object) -> str:
    if pd.isna(value):
        return "（空值）"
    if isinstance(value, pd.Timestamp):
        if value == value.normalize():
            return value.strftime("%Y-%m-%d")
        return value.strftime("%Y-%m-%d %H:%M")
    return str(value)


def _empty_figure(message: str = "暂无可绘制的数据") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(family=FONT_FAMILY, size=14, color="#94A3B8"),
    )
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def _require_column(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise ValueError(f"字段「{column}」不存在。")


# ---------------------------------------------------------------------------
# 总览 / 汇总相关
# ---------------------------------------------------------------------------


def missing_figure(overview: pd.DataFrame) -> go.Figure:
    """缺失值分布横向条形图（仅显示存在缺失的字段）。"""
    affected = overview.loc[overview["缺失数"] > 0, ["字段", "缺失数", "缺失率(%)"]].copy()
    if affected.empty:
        return _empty_figure("所有字段都没有缺失值")
    affected = affected.sort_values("缺失数", ascending=True).reset_index(drop=True)
    fig = go.Figure(
        go.Bar(
            x=affected["缺失数"],
            y=affected["字段"].astype(str),
            orientation="h",
            marker=dict(color=AMBER, cornerradius=5),
            customdata=affected["缺失率(%)"],
            text=affected["缺失数"].astype(str),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>缺失数：%{x:,}<br>缺失率：%{customdata:.2f}%<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=max(240, min(460, 46 * len(affected) + 90)), showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F7", title="缺失单元格数", rangemode="tozero")
    fig.update_yaxes(showgrid=False, title=None)
    return fig


def group_bar_figure(
    result: pd.DataFrame,
    group_cols: Iterable[str],
    metric: str,
    top_n: int = 12,
) -> go.Figure:
    """分组结果横向条形图：自动合并多个分组字段作为标签，并对 Top N 排序。"""
    groups = list(group_cols)
    if result.empty:
        return _empty_figure("没有分组结果")
    if metric not in result.columns:
        raise ValueError(f"指标「{metric}」不在分组结果中。")
    ordered = result.sort_values(by=metric, ascending=False, kind="mergesort").head(top_n).copy()
    if len(groups) == 1:
        labels = ordered[groups[0]].map(_display_label)
    else:
        labels = ordered[groups].apply(
            lambda row: " / ".join(_display_label(value) for value in row),
            axis=1,
        )
    values = ordered[metric]
    labels = labels.iloc[::-1].reset_index(drop=True)
    values = values.iloc[::-1].reset_index(drop=True)
    colors = [INDIGO] * len(values)
    if colors:
        colors[-1] = AMBER
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, cornerradius=5),
            text=[f"{value:,.2f}" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>" + metric + "：%{x:,.2f}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=max(300, min(560, 34 * len(values) + 110)), showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F7", title=metric, rangemode="tozero")
    fig.update_yaxes(showgrid=False, title=None)
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    """Pearson 相关系数热力图；缺失的相关系数显示为“—”。"""
    if corr.empty or corr.shape[0] < 2:
        return _empty_figure("至少需要两个有效数值字段")
    labels = [str(column) for column in corr.columns]
    z_values = corr.to_numpy(dtype="float64")
    text = [
        [f"{value:.2f}" if pd.notna(value) else "—" for value in row]
        for row in z_values
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z_values,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=[[0.0, "#93C5FD"], [0.5, "#FFFFFF"], [1.0, "#FDBA74"]],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=11, color="#1F2937"),
            hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
            colorbar=dict(title="r", thickness=12, outlinewidth=0, tickfont=dict(size=11)),
            xgap=3,
            ygap=3,
        )
    )
    _apply_base_layout(fig, height=max(360, min(620, 52 * len(labels) + 120)), showlegend=False)
    fig.update_layout(margin=dict(l=10, r=16, t=62, b=10))
    fig.update_xaxes(showgrid=False, tickangle=-25, side="top")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


# ---------------------------------------------------------------------------
# 可视化图表
# ---------------------------------------------------------------------------


def bar_figure(
    df: pd.DataFrame,
    x: str,
    y: str | None = None,
    agg: str = "sum",
    top_n: int | None = 10,
) -> go.Figure:
    """分类聚合柱状图；y 为空时按记录数统计。"""
    _require_column(df, x)
    if y is not None:
        _require_column(df, y)
    if agg not in {"sum", "mean", "count", "median"}:
        raise ValueError(f"不支持的聚合方式：{agg}。")
    if df.empty:
        return _empty_figure("当前数据为空")

    work = pd.DataFrame({"__x__": df[x].map(_display_label)})
    if y is None:
        grouped = work.groupby("__x__", dropna=False, observed=True).size().reset_index(name="__v__")
        value_title = "记录数"
    else:
        work["__y__"] = pd.to_numeric(df[y], errors="coerce").to_numpy()
        series = work.groupby("__x__", dropna=False, observed=True)["__y__"]
        if agg == "sum":
            values = series.sum(min_count=1)
        elif agg == "mean":
            values = series.mean()
        elif agg == "count":
            values = series.count()
        else:
            values = series.median()
        grouped = values.reset_index(name="__v__")
        value_title = f"{y}（{AGG_LABELS[agg]}）"

    grouped = grouped.dropna(subset=["__v__"]).sort_values("__v__", ascending=False, kind="mergesort")
    if top_n is not None and top_n > 0:
        grouped = grouped.head(top_n)
    grouped = grouped.reset_index(drop=True)
    if grouped.empty:
        return _empty_figure("没有可用于绘图的数值")
    top_label = "记录数" if y is None or agg == "count" else "均值"
    number_format = ",.0f" if top_label in {"记录数"} else ",.2f"
    fig = go.Figure(
        go.Bar(
            x=grouped["__x__"],
            y=grouped["__v__"],
            marker=dict(color=INDIGO, cornerradius=5),
            hovertemplate="%{x}<br>" + value_title + "：%{y:" + number_format + "}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=430, showlegend=False)
    fig.update_xaxes(title=x, tickangle=-25)
    fig.update_yaxes(title=value_title, rangemode="tozero")
    return fig


def line_figure(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    agg: str = "sum",
) -> go.Figure:
    """趋势折线图；重复的 x（以及可选的 color 分组）会先聚合。"""
    _require_column(df, x)
    _require_column(df, y)
    if color is not None:
        _require_column(df, color)
    if agg not in {"sum", "mean", "count", "median"}:
        raise ValueError(f"不支持的聚合方式：{agg}。")
    work = df.dropna(subset=[x]).copy()
    if work.empty:
        return _empty_figure("当前数据为空")

    if ptypes.is_numeric_dtype(work[x]) or ptypes.is_datetime64_any_dtype(work[x]):
        work["__x__"] = work[x]
    else:
        work["__x__"] = work[x].map(_display_label)
    work["__y__"] = pd.to_numeric(work[y], errors="coerce")
    group_cols = ["__x__"]
    if color is not None:
        work["__c__"] = work[color].map(_display_label)
        group_cols.append("__c__")

    series = work.groupby(group_cols, dropna=False, observed=True, sort=False)["__y__"]
    if agg == "sum":
        values = series.sum(min_count=1)
    elif agg == "mean":
        values = series.mean()
    elif agg == "count":
        values = series.count()
    else:
        values = series.median()
    grouped = values.reset_index(name="__v__").dropna(subset=["__v__"])
    sort_cols = ["__x__"] + (["__c__"] if color is not None else [])
    try:
        grouped = grouped.sort_values(sort_cols, kind="mergesort")
    except TypeError:
        grouped["__x__"] = grouped["__x__"].astype(str)
        grouped = grouped.sort_values(sort_cols, kind="mergesort")
    if len(grouped) > MAX_LINE_POINTS:
        grouped = grouped.tail(MAX_LINE_POINTS)
    grouped = grouped.reset_index(drop=True)
    if grouped.empty:
        return _empty_figure("没有可用于绘图的数值")

    value_title = "记录数（聚合）" if agg == "count" else f"{y}（{AGG_LABELS[agg]}）"
    labels = {"__x__": x, "__v__": value_title, "__c__": color or ""}
    fig = px.line(
        grouped,
        x="__x__",
        y="__v__",
        color="__c__" if color is not None else None,
        markers=len(grouped) <= 200,
        color_discrete_sequence=PALETTE,
        labels=labels,
        hover_data={"__c__": False} if color is not None else None,
    )
    fig.update_traces(line=dict(width=2.6), marker=dict(size=5))
    _apply_base_layout(fig, height=440, showlegend=color is not None)
    fig.update_layout(hovermode="closest", margin=dict(l=10, r=14, t=46 if color is not None else 14, b=10))
    fig.update_xaxes(title=x, showgrid=False)
    fig.update_yaxes(title=value_title, rangemode="tozero")
    return fig


def scatter_figure(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
) -> go.Figure:
    """散点图；超过 3,000 个点时使用固定随机种子抽样绘制。"""
    _require_column(df, x)
    _require_column(df, y)
    if color is not None:
        _require_column(df, color)
    work = df.dropna(subset=[x, y]).copy()
    if work.empty:
        return _empty_figure("所选字段没有成对的有效数值")
    work[x] = pd.to_numeric(work[x], errors="coerce")
    work[y] = pd.to_numeric(work[y], errors="coerce")
    work = work.dropna(subset=[x, y])
    if color is not None:
        work = work.dropna(subset=[color])
    if work.empty:
        return _empty_figure("所选字段没有成对的有效数值")
    if len(work) > MAX_SCATTER_POINTS:
        work = work.sample(n=MAX_SCATTER_POINTS, random_state=42)
    color_is_numeric = color is not None and ptypes.is_numeric_dtype(work[color])
    fig = px.scatter(
        work,
        x=x,
        y=y,
        color=color if color is not None else None,
        opacity=0.72,
        color_discrete_sequence=PALETTE,
        color_continuous_scale=["#F1EEFF", "#A99BF8", "#5B45E0"],
        labels={x: x, y: y, color: color or ""} if color is not None else {x: x, y: y},
    )
    fig.update_traces(marker=dict(size=8, line=dict(width=0)))
    _apply_base_layout(fig, height=440, showlegend=color is not None and not color_is_numeric)
    fig.update_xaxes(title=x, showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(title=y, gridcolor="#EEF2F7")
    if color is not None and color_is_numeric:
        fig.update_coloraxes(colorbar=dict(title=color, thickness=12, outlinewidth=0))
    return fig


def histogram_figure(
    df: pd.DataFrame,
    x: str,
    bins: int = 30,
    color: str | None = None,
) -> go.Figure:
    """数值分布直方图。"""
    _require_column(df, x)
    if color is not None:
        _require_column(df, color)
    work = df.dropna(subset=[x]).copy()
    if work.empty:
        return _empty_figure("所选字段没有有效数值")
    work[x] = pd.to_numeric(work[x], errors="coerce")
    work = work.dropna(subset=[x])
    if work.empty:
        return _empty_figure("所选字段没有有效数值")
    if color is not None:
        if work[color].nunique(dropna=False) > MAX_HISTOGRAM_CATEGORIES:
            return _empty_figure(f"分组字段取值超过 {MAX_HISTOGRAM_CATEGORIES} 个，请改选低基数分类字段")
        work[color] = work[color].map(_display_label)
    fig = px.histogram(
        work,
        x=x,
        nbins=max(5, int(bins)),
        color=color if color is not None else None,
        barmode="overlay",
        opacity=0.82,
        color_discrete_sequence=PALETTE,
        labels={x: x, color: color or ""} if color is not None else {x: x},
    )
    _apply_base_layout(fig, height=440, showlegend=color is not None)
    fig.update_layout(bargap=0.05)
    fig.update_xaxes(title=x, showgrid=False)
    fig.update_yaxes(title="频次", rangemode="tozero")
    return fig


def box_figure(df: pd.DataFrame, y: str, x: str | None = None) -> go.Figure:
    """箱线图：可选按分类字段分组展示分布。"""
    _require_column(df, y)
    if x is not None:
        _require_column(df, x)
    work = df.dropna(subset=[y]).copy()
    if work.empty:
        return _empty_figure("所选字段没有有效数值")
    work[y] = pd.to_numeric(work[y], errors="coerce")
    work = work.dropna(subset=[y])
    if work.empty:
        return _empty_figure("所选字段没有有效数值")
    if x is not None:
        work[x] = work[x].map(_display_label)
    fig = px.box(
        work,
        x=x if x is not None else None,
        y=y,
        color=x if x is not None else None,
        points="outliers",
        color_discrete_sequence=PALETTE,
        labels={y: y, x: x or ""} if x is not None else {y: y},
    )
    fig.update_traces(marker=dict(size=4, opacity=0.65), line=dict(width=1.8))
    _apply_base_layout(fig, height=440, showlegend=False)
    fig.update_xaxes(title=x or "", showgrid=False, tickangle=-20 if x is not None else 0)
    fig.update_yaxes(title=y, gridcolor="#EEF2F7")
    return fig


def pie_figure(counts: pd.DataFrame, top_n: int = 8, hole: float = 0.45) -> go.Figure:
    """根据完整的分类频次表绘制环形图；超出 Top N 的类别合并为“其他”。"""
    if counts is None or counts.empty:
        return _empty_figure("当前字段没有可统计的分类值")
    if top_n <= 0:
        raise ValueError("top_n 必须为正整数。")
    ordered = counts.sort_values("频次", ascending=False, kind="mergesort").reset_index(drop=True)
    top = ordered.head(top_n)[["分类值", "频次"]].copy()
    rest = ordered.iloc[top_n:]
    rows = [{"分类值": str(label), "频次": int(value)} for label, value in top.itertuples(index=False)]
    if not rest.empty:
        rows.append({"分类值": f"其他（{len(rest)} 类）", "频次": int(rest["频次"].sum())})
    data = pd.DataFrame(rows)
    fig = px.pie(
        data,
        names="分类值",
        values="频次",
        hole=hole,
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        textfont=dict(size=12, color="#FFFFFF"),
        marker=dict(line=dict(color="#FFFFFF", width=2)),
        hovertemplate="%{label}<br>频次：%{value:,}<br>占比：%{percent}<extra></extra>",
        sort=False,
    )
    _apply_base_layout(fig, height=420, showlegend=True)
    fig.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5, title=None),
    )
    return fig
