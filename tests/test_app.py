"""Streamlit 界面冒烟测试。

说明：新版 ``st.tabs(on_change="rerun")`` 的选中状态由前端维护，AppTest 无法模拟点击标签页，
因此这里通过会话状态键 ``main_tabs`` 切换标签页；真实浏览器中的点击行为在发布前单独验证。
表单提交会触发 rerun，Tests 在点击后重新固定 main_tabs，保证断言落在目标页签。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TABS = ["首轮分析", "数据总览", "数据清洗", "统计汇总", "分组统计", "可视化", "导出结果"]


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


def _briefing_need(at: AppTest, mode: str):
    briefing = at.session_state["briefing"]
    return next(need for need in briefing.needs if need.mode == mode)


class TestWelcomeAndLoading:
    def test_initial_page_shows_full_scene_library(self):
        at = _new_app()
        assert at.session_state["working"] is None
        assert len(at.file_uploader) == 1
        assert at.button(key="welcome_sales_btn").label == "销售订单示例"
        assert at.button(key="welcome_hr_btn").label == "员工绩效示例"
        assert at.button(key="sample_hr_sidebar").label == "员工绩效示例"
        text = _all_markdown(at)
        assert "从表格到结论，只需要四步" in text
        assert "数据安全提示" in text
        assert "应用场景库" in text
        for category in ("个人与家庭生活", "学习与教育", "职场办公", "商业与经营", "社区与公共服务", "数据分析和决策"):
            assert category in text
        for scene in ("记账理财", "问卷调研", "销售管理", "物流跟踪", "农业记录", "多方案对比"):
            assert scene in text

    def test_load_sales_shows_first_round_report_and_switches_to_hr(self):
        at = _new_app()
        _load_sales(at)
        working = at.session_state["working"]
        assert working.shape == (64, 14)
        assert at.session_state["source_kind"] == "sample"
        assert at.session_state["filename"] == "sales_orders.csv"
        assert [tab.label for tab in at.tabs] == TABS
        assert at.session_state["main_tabs"] == "首轮分析"
        assert at.session_state["briefing"] is not None
        text = _all_markdown(at)
        for required in (
            "1 · 文件识别摘要",
            "2 · 数据预处理报告",
            "3 · 应用场景匹配",
            "4 · 可选需求（按钮 / 提示词）",
            "5 · 请选择",
            "读取识别",
            "字段识别",
            "质量检查",
            "数据清洗建议",
            "数据转换建议",
            "数据校验",
            "结构处理",
            "质量报告",
            "原始数据保护",
            "问题清单",
            "订单编号",
        ):
            assert required in text, required
        assert any("前 3 行样例" in str(caption.value) for caption in at.caption)
        # 顶部大横幅已删除；新的预处理报告以“四个数字 + 九项速览”为主，明细收在折叠区
        assert "tf-hero" not in text
        assert "先看 4 个关键数字" in text
        assert "查看完整 9 项预处理报告（全部明细）" in [expander.label for expander in at.expander]
        assert "查看完整问题清单" in " ".join(expander.label for expander in at.expander)
        needs = at.session_state["briefing"].needs
        assert 3 <= len(needs) <= 8
        assert len([button for button in at.button if (button.key or "").startswith("need_btn_")]) == len(needs)
        assert at.button(key="need_btn_1").label.startswith("【1】场景：")
        assert len(at.code) == len(needs)
        assert "请按“场景：" in at.code[0].value
        assert "并先给出预处理与质量报告。" in at.code[0].value
        assert "共 14 个字段" in text or "字段列表（全部）" in text
        assert "主键 / 唯一键候选" in text

        # 首轮不自动清洗：原始快照、工作数据仍是 64 行
        assert at.session_state["raw"].shape == (64, 14)
        assert at.session_state["working"].shape == (64, 14)

        _goto(at, "数据总览")
        metrics = {metric.label: metric.value for metric in at.metric}
        assert metrics["数据行数"] == "64"
        assert metrics["字段数"] == "14"
        assert metrics["数值字段"] == "6"
        assert metrics["缺失单元格"] == "11"
        assert metrics["重复行"] == "2"
        assert "体检结论" in _all_markdown(at)

        at.button(key="sample_hr_sidebar").click()
        at.run()
        _assert_ok(at, "switch to hr")
        assert at.session_state["working"].shape == (37, 11)
        assert at.session_state["filename"] == "employee_performance.csv"
        assert at.session_state["main_tabs"] == "首轮分析"
        hr_briefing = at.session_state["briefing"]
        assert hr_briefing.scenes[0].full_name == "职场办公 · 人事考勤"
        assert hr_briefing.report.sensitive_fields == ["姓名"]
        assert any("隐私提示" in str(markdown.value) for markdown in at.markdown)
        assert at.session_state["raw"].shape == (37, 11)


class TestCleaningConfirmation:
    def test_dedupe_missing_undo_reset_text_clean_require_confirmation(self):
        at = _new_app()
        _load_sales(at)
        raw: pd.DataFrame = at.session_state["raw"]
        _goto(at, "数据清洗")

        # 生成去重方案：只进入待确认，不改工作数据
        _click_and_stay(at, "数据清洗", "FormSubmitter:form_duplicates-生成去重方案")
        assert at.session_state["pending_clean"] is not None
        assert at.session_state["working"].shape == (64, 14)
        assert len(at.session_state["undo"]) == 0
        assert any("待确认的清洗方案" in str(element.value) for element in at.markdown)
        assert at.button(key="clean_confirm_apply").label == "确认并应用"

        # 确认后应用并写变更记录
        _click_and_stay(at, "数据清洗", "clean_confirm_apply")
        assert at.session_state["working"].shape == (62, 14)
        assert len(at.session_state["undo"]) == 1
        assert int(at.session_state["working"].duplicated().sum()) == 0
        assert at.session_state["clean_log"][0]["操作说明"].startswith("已按全部字段删除 2 行重复数据")
        assert any("已确认并应用" in message.value for message in at.success)

        # 撤销
        _click_and_stay(at, "数据清洗", "clean_undo_btn")
        assert at.session_state["working"].shape == (64, 14)
        assert len(at.session_state["undo"]) == 0
        assert at.session_state["clean_log"] == []

        # 缺失值处理同样需要确认：默认删除所有含缺失字段的行
        _click_and_stay(at, "数据清洗", "FormSubmitter:form_missing-生成缺失值处理方案")
        assert at.session_state["pending_clean"] is not None
        assert at.session_state["working"].shape == (64, 14)
        _click_and_stay(at, "数据清洗", "clean_confirm_apply")
        missing_fields = [column for column in raw.columns if raw[column].isna().any()]
        expected = raw.dropna(subset=missing_fields)
        assert len(at.session_state["working"]) == len(expected)
        assert len(at.session_state["working"]) < len(raw)
        assert len(at.session_state["undo"]) == 1
        assert any("已删除" in message.value and "缺失值" in message.value for message in at.success)
        assert len(at.session_state["clean_log"]) == 1

        # 恢复原始数据
        _click_and_stay(at, "数据清洗", "clean_reset_btn")
        assert at.session_state["working"].shape == (64, 14)
        assert len(at.session_state["undo"]) == 0
        assert at.session_state["clean_log"] == []
        assert int(at.session_state["working"].duplicated().sum()) == 2

        # 文本清理（同样先确认）
        raw_text = raw.select_dtypes(exclude="number")
        assert any(str(value) != str(value).strip() for value in raw["区域"])
        _click_and_stay(at, "数据清洗", "FormSubmitter:form_text-生成文本清理方案")
        assert at.session_state["pending_clean"] is not None
        assert at.session_state["working"].shape == (64, 14)
        _click_and_stay(at, "数据清洗", "clean_confirm_apply")
        cleaned = at.session_state["working"]
        assert cleaned.shape == (64, 14)
        assert len(at.session_state["undo"]) == 1
        for column in raw_text.columns:
            values = cleaned[column].dropna().astype(str)
            assert all(value == value.strip() and "  " not in value for value in values)
        assert set(cleaned["区域"].dropna()) == set(raw["区域"].dropna().str.strip())
        assert len(at.session_state["clean_log"]) == 1
        assert "已清理" in at.session_state["clean_log"][0]["操作说明"]

    def test_cancel_pending_cleaning_keeps_working_data(self):
        at = _new_app()
        _load_sales(at)
        _goto(at, "数据清洗")
        _click_and_stay(at, "数据清洗", "FormSubmitter:form_duplicates-生成去重方案")
        assert at.session_state["pending_clean"] is not None
        _click_and_stay(at, "数据清洗", "clean_confirm_cancel")
        assert at.session_state["pending_clean"] is None
        assert at.session_state["working"].shape == (64, 14)
        assert at.session_state["clean_log"] == []

    def test_invalid_constant_fill_shows_error_and_keeps_data(self):
        at = _new_app()
        _load_sales(at)
        _goto(at, "数据清洗")
        at.text_input(key="miss_const_1").set_value("未知")
        at.radio(key="miss_strategy_1").set_value("常量填充")
        _click_and_stay(at, "数据清洗", "FormSubmitter:form_missing-生成缺失值处理方案")
        assert at.session_state["pending_clean"] is None
        assert at.session_state["working"].shape == (64, 14)
        assert len(at.session_state["undo"]) == 0
        assert any("必须是数字" in message.value for message in at.error)


class TestBriefingFlow:
    def test_need_button_then_confirm_strategy_and_view_result(self):
        at = _new_app()
        _load_sales(at)
        need = _briefing_need(at, "group_rank")
        dataset_id = at.session_state["dataset_id"]
        _click_and_stay(at, "首轮分析", f"need_btn_{need.id}")
        assert at.session_state["selected_need_id"] == need.id
        assert at.session_state["need_stage"] == "confirm"
        assert at.session_state["guided_result"] is None
        _assert_ok(at, "select need")
        text = _all_markdown(at)
        assert "需求确认与清洗策略" in text
        assert "确认后才会执行" in text
        assert "不会并入本次按钮分析" in text
        assert "原始上传快照的独立副本" in text
        assert at.radio(key=f"guide_dup_{dataset_id}_{need.id}").value == "保留重复行（仅标记）"
        assert at.radio(key=f"guide_missing_{dataset_id}_{need.id}").value == "保留缺失值（仅标记）"
        assert at.button(key=f"need_cancel_btn").label == "取消并重新选择"

        # 修改其中几项策略后确认
        at.radio(key=f"guide_dup_{dataset_id}_{need.id}").set_value("删除重复行（保留首次出现）")
        at.radio(key=f"guide_missing_{dataset_id}_{need.id}").set_value("用众数填充")
        at.radio(key=f"guide_text_{dataset_id}_{need.id}").set_value("清理首尾与连续空白")
        _click_and_stay(at, "首轮分析", "FormSubmitter:form_guided_confirm-确认策略并执行分析")
        assert at.session_state["need_stage"] == "done"
        result = at.session_state["guided_result"]
        assert result is not None
        assert result.need.id == need.id
        assert result.before_rows == 64
        assert result.after_rows == 62
        assert result.cleaned_df.shape == (62, 14)
        assert any("删除 2 行重复数据" in text for text in result.decisions)
        assert any("众数" in text for text in result.decisions)
        assert result.tables
        assert list(result.issues.columns) == ["级别", "问题类别", "字段", "数量", "影响范围", "推荐处理方式", "需用户确认"]
        assert result.steps
        assert any("【Excel 公式】" in step for step in result.steps)
        assert any("【数据透视】" in step for step in result.steps)
        # 原始数据与当前工作数据均未被改写
        assert at.session_state["raw"].shape == (64, 14)
        assert at.session_state["working"].shape == (64, 14)
        assert at.session_state["clean_log"] == []
        result_text = _all_markdown(at)
        assert "处理结果" in result_text
        assert "预处理与清洗变更说明" in result_text
        assert "问题清单（清洗后分析副本）" in result_text
        assert "假设与需确认项" in result_text
        assert "可复现操作步骤" in result_text
        assert "下载本次结果" in result_text
        assert at.button(key="need_restart_btn").label == "重新确认清洗策略"
        assert at.button(key="need_clear_btn").label == "更换需求"
        assert any(button.label == "下载本次结果（Excel）" for button in at.get("download_button"))

    def test_goal_text_matches_existing_candidate_need(self):
        at = _new_app()
        _load_sales(at)
        at.text_input(key="goal_text").set_value("按区域看销售额趋势")
        _click_and_stay(at, "首轮分析", "goal_match_btn")
        assert at.session_state["selected_need_id"] is not None
        need = next(need for need in at.session_state["briefing"].needs if need.id == at.session_state["selected_need_id"])
        assert need.mode == "trend"
        assert at.session_state["need_stage"] == "confirm"

    def test_number_selection_and_unknown_goal_are_handled(self):
        at = _new_app()
        _load_sales(at)
        at.selectbox(key="need_select").set_value(2)
        _click_and_stay(at, "首轮分析", "need_use_number_btn")
        assert at.session_state["selected_need_id"] == 2
        assert at.session_state["need_stage"] == "confirm"
        # 换一个全新 app，避免 AppTest 对已消失的表单控件状态做清理。
        at2 = _new_app()
        _load_sales(at2)
        at2.text_input(key="goal_text").set_value("帮我把利润翻三倍")
        _click_and_stay(at2, "首轮分析", "goal_match_btn")
        assert at2.session_state["selected_need_id"] is None
        assert any("没有在当前 3-8 个可执行需求中匹配到" in str(element.value) for element in at2.warning)

    def test_hr_guided_result_does_not_expose_sensitive_values(self):
        at = _new_app()
        _load_sales(at)
        at.button(key="sample_hr_sidebar").click()
        at.run()
        need = _briefing_need(at, "group_rank")
        _click_and_stay(at, "首轮分析", f"need_btn_{need.id}")
        _click_and_stay(at, "首轮分析", "FormSubmitter:form_guided_confirm-确认策略并执行分析")
        result = at.session_state["guided_result"]
        assert result is not None
        display = result.tables[0].frame
        assert "姓名" not in display.columns
        assert result.issues is not None
        assert any("敏感字段" in text for text in result.assumptions)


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

        # 导出页应生成三个下载按钮，且分析工作簿新增首轮报告与清洗记录工作表
        _goto(at, "导出结果")
        download_buttons = at.get("download_button")
        assert len(download_buttons) == 3
        assert {button.label for button in download_buttons} == {"下载 CSV", "下载 Excel", "下载分析工作簿"}
        assert all(not button.disabled for button in download_buttons)
        export_text = _all_markdown(at)
        assert "完整分析工作簿" in export_text
        for sheet in ("清洗记录", "问题清单", "预处理报告"):
            assert sheet in export_text

    def test_hr_dataset_analysis_smoke(self):
        at = _new_app()
        at.button(key="welcome_hr_btn").click()
        at.run()
        _assert_ok(at, "load hr")
        assert at.session_state["working"].shape == (37, 11)
        assert at.session_state["main_tabs"] == "首轮分析"
        hr_text = _all_markdown(at)
        assert "姓名" in hr_text
        assert "隐私提示" in hr_text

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
