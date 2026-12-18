"""应用场景库与场景匹配测试。"""

from __future__ import annotations

import pandas as pd

from tableflow.library import (
    SCENE_CATEGORIES,
    SCENES,
    match_scenes,
    scene_by_full_name,
    scene_library_rows,
)
from tableflow.samples import load_sample_data


EXPECTED_CATEGORIES = {
    "个人与家庭生活": ["记账理财", "家庭采购与库存", "健康管理", "旅行规划", "保单/证件管理", "租房买房对比"],
    "学习与教育": ["学习计划", "成绩分析", "作业/报名统计", "问卷调研", "教师教务管理"],
    "职场办公": ["销售管理", "项目进度", "人事考勤", "会议排班", "库存盘点", "客服工单"],
    "商业与经营": ["电商运营", "门店进销存", "财务报表", "营销投放", "物流跟踪", "供应商管理"],
    "社区与公共服务": ["活动报名", "社区登记", "学校/医院管理", "农业记录"],
    "数据分析和决策": ["趋势分析", "分组汇总", "异常发现", "多方案对比"],
}


def test_scene_library_keeps_all_six_categories_and_scenes():
    actual = {category: list(scenes) for category, scenes in SCENE_CATEGORIES}
    assert actual == EXPECTED_CATEGORIES
    assert len(SCENES) == 31
    assert len({scene.full_name for scene in SCENES}) == 31
    assert len(scene_library_rows()) == 31


def test_all_scenes_have_keywords_and_can_be_looked_up():
    assert all(scene.keywords for scene in SCENES)
    assert scene_by_full_name("职场办公 · 销售管理").name == "销售管理"
    try:
        scene_by_full_name("不存在 · 场景")
    except KeyError:
        pass
    else:  # pragma: no cover
        raise AssertionError("不存在的场景应抛出 KeyError")


def test_sales_matches_sales_management_with_field_evidence():
    matches = match_scenes(load_sample_data("sales"))
    assert matches
    assert matches[0].full_name == "职场办公 · 销售管理"
    assert not matches[0].generic
    assert "订单" in matches[0].matched_keywords
    assert "订单编号" in matches[0].matched_fields
    assert 1 <= len(matches) <= 3


def test_hr_matches_attendance_and_not_sales_first():
    matches = match_scenes(load_sample_data("hr"))
    assert matches[0].full_name == "职场办公 · 人事考勤"
    assert "员工编号" in matches[0].matched_fields
    assert 1 <= len(matches) <= 3


def test_structural_fallback_is_marked_generic_and_not_fabricated():
    df = pd.DataFrame(
        {
            "编号": [1, 2, 3],
            "数值": [1.1, 2.2, 3.3],
            "日期": ["2025-01-01", "2025-01-02", "2025-01-03"],
        }
    )
    matches = match_scenes(df)
    assert 1 <= len(matches) <= 3
    assert all(match.generic for match in matches)
    assert matches[0].full_name == "数据分析和决策 · 趋势分析"
    assert "未命中业务专属关键词" in matches[0].reason
    assert "日期" in matches[0].reason


def test_excluded_sensitive_fields_are_not_used_as_evidence():
    df = pd.DataFrame(
        {
            "客户姓名": ["张三", "李四", "王五"],
            "金额": [10, 20, 30],
        }
    )
    matches = match_scenes(df, excluded_fields=["客户姓名"])
    for match in matches:
        assert "客户姓名" not in match.matched_fields
