"""首轮识别与预处理诊断测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from tableflow.preflight import (
    FieldProfile,
    FileInfo,
    build_preflight,
    diagnose_quality,
    fields_frame,
    issue_frame,
    mask_sensitive_frame,
    section_digest,
    sections_frame,
)
from tableflow.samples import load_sample_data

ALLOWED_STATUSES = {"正常", "需确认", "异常"}


def make_file(df: pd.DataFrame, filename: str = "demo.csv", file_type: str = "CSV 文本") -> FileInfo:
    return FileInfo(
        filename=filename,
        file_type=file_type,
        encoding="UTF-8（带 BOM）",
        delimiter="逗号 (,)",
        sheet_names=["数据"],
        active_sheet="数据",
        rows=len(df),
        columns=df.shape[1],
        source_kind="upload",
    )


def test_sales_field_identification():
    df = load_sample_data("sales")
    report = build_preflight(df, make_file(df, "sales_orders.csv"))
    fields = {profile.name: profile for profile in report.fields}

    assert report.file.rows == 64 and report.file.columns == 14
    assert fields["订单编号"].role == "主键候选"
    assert fields["订单日期"].date_like
    assert fields["订单日期"].date_format == "YYYY-MM-DD"
    assert fields["销售数量"].numeric and fields["销售数量"].role == "数值字段"
    assert len(report.numeric_fields) == 6
    assert "订单编号" not in report.numeric_fields
    assert {"区域", "城市", "产品类别", "产品名称", "销售渠道", "是否退货"} <= set(report.categorical_fields)
    assert report.sensitive_fields == []
    assert report.key_candidates[0].field == "订单编号"
    assert report.key_candidates[0].duplicate_rows == 2
    assert report.key_candidates[0].unique_ratio == pytest.approx(96.88, abs=0.02)
    assert fields["客户满意度"].unit == "未标注"
    assert report.numeric_text_fields == []
    assert report.preview.shape == (3, 14)


def test_sales_quality_issues_and_sections():
    df = load_sample_data("sales")
    report = build_preflight(df, make_file(df, "sales_orders.csv"))
    quality = report.quality
    assert (quality.rows, quality.columns) == (64, 14)
    assert quality.missing_cells == 11
    assert quality.duplicate_rows == 2
    assert quality.missing_fields == 5
    assert quality.outlier_cells == 12
    assert quality.outlier_fields == 3
    assert quality.enum_issues == 3
    assert quality.overall_status == "异常"

    issue_map = {(issue.category, issue.field): issue for issue in report.issues}
    assert issue_map[("重复行", "（整行）")].count == 2
    assert issue_map[("重复行", "（整行）")].severity == "异常"
    assert issue_map[("缺失值", "销售额")].count == 2
    assert issue_map[("异常值（IQR）", "销售额")].count == 3
    assert issue_map[("枚举不一致", "区域")].count == 1
    assert issue_map[("文本格式", "区域")].count == 1
    assert issue_map[("唯一性校验", "订单编号")].count == 2
    assert len(report.issues) == 16

    sections = {section.title: section for section in report.sections}
    assert [section.index for section in report.sections] == list(range(1, 10))
    assert list(sections) == [
        "读取识别",
        "字段识别",
        "质量检查",
        "数据清洗建议",
        "数据转换建议",
        "数据校验",
        "结构处理",
        "质量报告",
        "原始数据保护",
    ]
    assert all(section.status in ALLOWED_STATUSES for section in report.sections)
    all_text = "\n".join(item for section in report.sections for item in section.items)
    for required in (
        "编码", "分隔符", "表头行", "数据区域", "主键", "分类字段", "缺失率", "重复率",
        "异常值", "格式不一致", "枚举不一致", "逻辑", "去重", "空白", "文本规范化",
        "类型转换", "日期标准化", "单位统一", "分类编码", "计算列", "合并 / 拆分列", "行列转置",
        "范围校验", "唯一性校验", "枚举校验", "逻辑一致性校验",
        "多表合并 / 关联", "排序 / 筛选", "分组汇总", "数据透视", "拆分工作表",
        "问题数量", "推荐处理", "需用户确认", "原始数据副本", "撤销",
    ):
        assert required in all_text, required
    assert sections["数据清洗建议"].status == "需确认"
    assert sections["质量报告"].status == "异常"
    assert sections["原始数据保护"].status == "正常"


def test_section_digest_condenses_report_without_new_claims():
    df = load_sample_data("sales")
    report = build_preflight(df, make_file(df, "sales_orders.csv"))
    rows = section_digest(report)
    assert len(rows) == 9
    assert [row["index"] for row in rows] == list(range(1, 10))
    assert [row["title"] for row in rows] == [section.title for section in report.sections]
    assert all(row["status"] in ALLOWED_STATUSES for row in rows)
    assert all(0 < len(row["summary"]) <= 120 for row in rows)
    by_index = {row["index"]: row for row in rows}
    assert "64" not in by_index[3]["summary"] or "11" in by_index[3]["summary"]
    assert "缺失 11 格" in by_index[3]["summary"]
    assert "重复 2 行" in by_index[3]["summary"]
    assert "订单编号" in by_index[2]["summary"]
    assert "单表" in by_index[7]["summary"]
    assert "已手动清洗 0 步" not in by_index[9]["summary"]
    rows_with_steps = section_digest(report, clean_steps=2)
    assert "已手动清洗 2 步" in rows_with_steps[8]["summary"]


def test_hr_privacy_masking_and_logic_issue():
    df = load_sample_data("hr")
    report = build_preflight(df, make_file(df, "employee_performance.csv"))
    assert report.sensitive_fields == ["姓名"]
    assert "姓名" in report.preview.columns
    first_name = str(df["姓名"].iloc[0])
    assert first_name not in str(report.preview["姓名"].iloc[0])
    assert "**" in str(report.preview["姓名"].iloc[0])
    assert any(issue.category == "隐私提示" for issue in report.issues)
    rate_issue = next(
        issue for issue in report.issues if issue.field == "完成率(%)" and issue.category == "逻辑/范围"
    )
    assert rate_issue.severity == "需确认"
    assert "0–100" in rate_issue.scope
    fields = {profile.name: profile for profile in report.fields}
    assert fields["完成率(%)"].unit == "%"
    assert fields["绩效评分"].unit == "未标注"
    assert fields["员工编号"].key_candidate


def test_format_enum_logic_and_numeric_text_detection():
    df = pd.DataFrame(
        {
            "开始日期": ["2025-01-01", "2025/02/01", "2025-03-01"],
            "结束日期": ["2024-12-31", "2025-03-01", "2025-02-01"],
            "数量": [1, -2, 3],
            "完成率": [95, 105, 80],
            "折扣": [0.9, 1.2, 0.8],
            "文本数值": ["1,000", "2,000", "3,000"],
            "类别": ["A", "a", "B"],
            "备注": ["x ", "x", "y"],
        }
    )
    report = build_preflight(df, make_file(df))
    fields: dict[str, FieldProfile] = {profile.name: profile for profile in report.fields}
    assert fields["开始日期"].date_like
    assert fields["开始日期"].date_format.startswith("多种格式")
    assert fields["文本数值"].numeric_text
    assert fields["类别"].categorical
    assert fields["数量"].numeric

    categories = {issue.category for issue in report.issues}
    assert {"格式不一致", "类型/格式", "枚举不一致", "文本格式", "逻辑/范围"} <= categories
    logic_issues = [issue for issue in report.issues if issue.category == "逻辑/范围"]
    assert any(issue.field == "数量" and issue.count == 1 for issue in logic_issues)
    assert any(issue.field == "完成率" and issue.count == 1 for issue in logic_issues)
    assert any(issue.field == "折扣" and issue.count == 1 for issue in logic_issues)
    date_conflict = [issue for issue in logic_issues if "→" in issue.field]
    assert date_conflict and date_conflict[0].severity == "异常"
    assert date_conflict[0].count == 2
    enum_issue = next(issue for issue in report.issues if issue.category == "枚举不一致" and issue.field == "类别")
    assert enum_issue.count == 1


def test_sensitive_value_patterns_are_detected_and_masked():
    df = pd.DataFrame(
        {
            "姓名": ["张三", "李四", "王五", "赵六", "钱七"],
            "手机": ["13800138000"] * 5,
            "联系方式": ["a@example.com"] * 5,
        }
    )
    report = build_preflight(df, make_file(df))
    assert {"姓名", "手机", "联系方式"} <= set(report.sensitive_fields)
    assert report.issues[-1].category == "隐私提示"
    assert report.issues[-1].count == 3
    as_text = report.preview.astype(str).to_string()
    assert "13800138000" not in as_text
    assert "a@example.com" not in as_text
    assert "张三" not in as_text


def test_frame_helpers_and_quality_recheck_after_cleaning():
    df = load_sample_data("sales")
    report = build_preflight(df, make_file(df))
    fields = fields_frame(report.fields)
    assert list(fields.columns) == ["字段", "类型", "角色", "单位", "日期格式", "缺失数", "缺失率(%)", "唯一值数", "示例值", "敏感"]
    issues = issue_frame(report.issues)
    assert list(issues.columns) == ["级别", "问题类别", "字段", "数量", "影响范围", "推荐处理方式", "需用户确认"]
    assert len(issues) == 16
    sections = sections_frame(report.sections)
    assert list(sections.columns) == ["序号", "检查项", "状态", "说明"]
    assert len(sections) == 9

    cleaned = df.drop_duplicates().reset_index(drop=True)
    profiles, post_issues = diagnose_quality(cleaned)
    assert len(profiles) == 14
    assert not any(issue.category == "重复行" for issue in post_issues)
    masked = mask_sensitive_frame(pd.DataFrame({"姓名": ["张三"]}), ["姓名"])
    assert masked.iloc[0, 0] == "张**"


def test_preflight_does_not_modify_input_and_reports_text_sheet_concept():
    df = load_sample_data("sales")
    before = df.copy(deep=True)
    report = build_preflight(df, make_file(df, "sales_orders.csv"))
    pd.testing.assert_frame_equal(df, before)
    read_items = "\n".join(report.sections[0].items)
    assert "文本文件按单表解析" in read_items
    assert "读取器移除完全空白行列后的有效区域" in read_items
    # 示例 JSON 等非表格文件由解析层拒绝，诊断层只面对有效 DataFrame。
    assert report.sections[0].status == "正常"
