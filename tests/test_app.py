"""Streamlit 界面冒烟测试。

说明：新版 ``st.tabs(on_change="rerun")`` 的选中状态由前端维护，AppTest 无法模拟点击标签页，
因此这里通过会话状态键 ``main_tabs`` 切换标签页；真实浏览器中的点击行为在发布前单独验证。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TABS = ["数据总览", "数据清洗", "统计汇总", "分组统计", "可视化", "导出结果"]


def _assert_ok(at: AppTest, label: str = "") -> None:
    assert not at.exception, f"{label}: {[str(e.value) for e in at.exception]}"


def _new_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    _assert_ok(at, "initial")
    return at


def _load_sales(at: AppTest) -> None:
    at.button(key="welcome_sales_btn").click()
    at.run()
    _assert_ok(at, "load sales")


def _goto(at: AppTest, tab: str) -> None:
    at.session_state["main_tabs"] = tab
    at.run()
    _assert_ok(at, tab)


def _click_and_stay(at: AppTest, tab: str, key: str) -> None:
    at.button(key=key).click()
    at.session_state["main_tabs"] = tab
    at.run()
    _assert_ok(at, f"{tab}:{key}")


def _all_markdown(at: AppTest) -> str:
    return "\n".join(str(element.value) for element in at.markdown)


class TestWelcomeAndLoading:
    def test_initial_page(self):
        at = _new_app()
        assert at.session_state["working"] is None
        assert len(at.file_uploader) == 1
        assert at.button(key="welcome_sales_btn").label == "销售订单示例"
        assert at.button(key="welcome_hr_btn").label == "员工绩效示例"
        assert at.button(key="sample_hr_sidebar").label == "员工绩效示例"
        text = _all_markdown(at)
        assert "从表格到结论，只需要四步" in text
        assert "数据安全提示" in text

    def test_load_sales_and_switch_to_hr(self):
        at = _new_app()
        _load_sales(at)
        working = at.session_state["working"]
        assert working.shape == (64, 14)
        assert at.session_state["source_kind"] == "sample"
        assert at.session_state["filename"] == "sales_orders.csv"
        metrics = {metric.label: metric.value for metric in at.metric}
        assert metrics["数据行数"] == "64"
        assert metrics["字段数"] == "14"
        assert metrics["数值字段"] == "6"
        assert metrics["缺失单元格"] == "11"
        assert metrics["重复行"] == "2"
        assert [tab.label for tab in at.tabs] == TABS
        tabs_text = _all_markdown(at)
        assert "数据总览" in tabs_text and "体检结论" in tabs_text
        assert "缺失值分布" in tabs_text

        at.button(key="sample_hr_sidebar").click()
        at.run()
        _assert_ok(at, "switch to hr")
        assert at.session_state["working"].shape == (37, 11)
        assert at.session_state["filename"] == "employee_performance.csv"
        metrics = {metric.label: metric.value for metric in at.metric}
        assert metrics["数据行数"] == "37"
        assert metrics["重复行"] == "1"


class TestCleaningFlow:
    def test_dedupe_missing_undo_reset_text_clean(self):
        at = _new_app()
        _load_sales(at)
        raw: pd.DataFrame = at.session_state["raw"]
        _goto(at, "数据清洗")

        # 去重
        _click_and_stay(at, "数据清洗", "FormSubmitter:form_duplicates-删除重复行")
        assert at.session_state["working"].shape == (62, 14)
        assert len(at.session_state["undo"]) == 1
        assert int(at.session_state["working"].duplicated().sum()) == 0
        assert at.session_state["version"] == 2
        assert any("删除 2 行重复数据" in message.value for message in at.success)

        # 撤销
        _click_and_stay(at, "数据清洗", "clean_undo_btn")
        assert at.session_state["working"].shape == (64, 14)
        assert len(at.session_state["undo"]) == 0
        assert at.session_state["version"] == 3

        # 删除缺失行（默认选中所有含缺失字段 + 删除缺失行）
        _click_and_stay(at, "数据清洗", "FormSubmitter:form_missing-应用缺失值处理")
        missing_fields = [column for column in raw.columns if raw[column].isna().any()]
        expected = raw.dropna(subset=missing_fields)
        assert len(at.session_state["working"]) == len(expected)
        assert len(at.session_state["working"]) < len(raw)
        assert len(at.session_state["undo"]) == 1
        assert any("已删除" in message.value and "缺失值" in message.value for message in at.success)

        # 恢复原始数据
        _click_and_stay(at, "数据清洗", "clean_reset_btn")
        assert at.session_state["working"].shape == (64, 14)
        assert len(at.session_state["undo"]) == 0
        assert int(at.session_state["working"].duplicated().sum()) == 2

        # 文本清理（默认选择全部文本字段）
        raw_text = raw.select_dtypes(exclude="number")
        assert any(str(value) != str(value).strip() for value in raw["区域"])
        _click_and_stay(at, "数据清洗", "FormSubmitter:form_text-清理文本字段")
        cleaned = at.session_state["working"]
        assert cleaned.shape == (64, 14)
        assert len(at.session_state["undo"]) == 1
        for column in raw_text.columns:
            values = cleaned[column].dropna().astype(str)
            assert all(value == value.strip() and "  " not in value for value in values)
        # 清理只改空白，不改变区域分布
        assert set(cleaned["区域"].dropna()) == set(raw["区域"].dropna().str.strip())

    def test_invalid_constant_fill_shows_error_and_keeps_data(self):
        at = _new_app()
        _load_sales(at)
        _goto(at, "数据清洗")
        # 常量填充使用非数字常量，但默认字段包含数值列 → 界面应给出错误提示且不提交
        at.text_input(key="miss_const_1").set_value("未知")
        at.radio(key="miss_strategy_1").set_value("常量填充")
        at.button(key="FormSubmitter:form_missing-应用缺失值处理").click()
        at.session_state["main_tabs"] = "数据清洗"
        at.run()
        _assert_ok(at, "invalid constant")
        assert at.session_state["working"].shape == (64, 14)
        assert len(at.session_state["undo"]) == 0
        assert any("必须是数字" in message.value for message in at.error)


class TestAnalysisTabs:
    def test_summary_group_frequency_visualization_export(self):
        at = _new_app()
        _load_sales(at)

        _goto(at, "统计汇总")
        summary = at.session_state["summary_result"]
        assert summary is not None
        assert summary.shape == (6, 10)  # 6 个数值字段 + 字段列 + 9 个默认指标
        assert "销售额" in summary["字段"].tolist()
        sales_row = summary.set_index("字段").loc["销售额"]
        assert sales_row["计数"] == 62
        assert sales_row["缺失"] == 2
        assert any("描述统计表" in str(element.value) for element in at.markdown)

        _goto(at, "分组统计")
        group = at.session_state["group_result"]
        assert group is not None
        assert "记录数" in group.columns
        assert "销售额·求和" in group.columns
        assert int(group["记录数"].sum()) == 64
        version = at.session_state["version"]
        assert at.segmented_control(key=f"group_mode_{version}").value == "分组汇总"

        # 切换到归类频次
        at.segmented_control(key=f"group_mode_{version}").set_value("归类频次")
        at.session_state["main_tabs"] = "分组统计"
        at.run()
        _assert_ok(at, "frequency mode")
        frequency = at.session_state["freq_result"]
        assert frequency is not None
        assert list(frequency.columns) == ["分类值", "频次", "占比(%)"]
        assert frequency["频次"].sum() == 64
        assert frequency["占比(%)"].sum() == 100.0

        # 六种图表
        _goto(at, "可视化")
        for chart_type in ["柱状图", "折线图", "散点图", "直方图", "箱线图", "环形图"]:
            at.segmented_control(key=f"chart_type_{version}").set_value(chart_type)
            at.session_state["main_tabs"] = "可视化"
            at.run()
            _assert_ok(at, f"viz {chart_type}")
            assert len(at.get("plotly_chart")) >= 1
            assert at.segmented_control(key=f"chart_type_{version}").value == chart_type

        # 导出页应生成三个下载按钮
        _goto(at, "导出结果")
        download_buttons = at.get("download_button")
        assert len(download_buttons) == 3
        assert {button.label for button in download_buttons} == {"下载 CSV", "下载 Excel", "下载分析工作簿"}
        assert all(not button.disabled for button in download_buttons)
        assert "完整分析工作簿" in _all_markdown(at)

    def test_hr_dataset_analysis_smoke(self):
        at = _new_app()
        at.button(key="welcome_hr_btn").click()
        at.run()
        _assert_ok(at, "load hr")
        assert at.session_state["working"].shape == (37, 11)

        _goto(at, "统计汇总")
        assert at.session_state["summary_result"] is not None
        assert "月度业绩" in at.session_state["summary_result"]["字段"].tolist()

        _goto(at, "分组统计")
        group = at.session_state["group_result"]
        assert group is not None and int(group["记录数"].sum()) == 37
        assert group["区域" if "区域" in group.columns else "部门"].notna().any()

        _goto(at, "导出结果")
        _assert_ok(at, "hr export")
        assert len(at.get("download_button")) == 3
