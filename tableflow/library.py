"""应用场景库与基于字段/内容的场景匹配。

场景库严格保留 6 大类别下的全部场景；这里只负责描述与匹配，不做任何数据修改。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import pandas as pd
from pandas.api import types as ptypes

from .analysis import suggest_group_columns

# ---------------------------------------------------------------------------
# 场景库（6 大类，全部保留，不增删场景名称）
# ---------------------------------------------------------------------------

_SCENE_KEYWORDS: dict[str, tuple[str, ...]] = {
    # 1. 个人与家庭生活
    "记账理财": (
        "记账", "收支", "收入", "支出", "预算", "余额", "账户", "消费", "交易", "账单",
        "生活费", "储蓄", "理财", "还款", "工资",
    ),
    "家庭采购与库存": (
        "采购", "购买", "物品", "日用品", "库存", "存货", "保质期", "消耗", "补货", "家用",
        "食品", "存放", "品牌", "规格",
    ),
    "健康管理": (
        "体重", "血压", "血糖", "心率", "步数", "睡眠", "运动", "饮食", "体温", "用药",
        "体检", "症状", "锻炼",
    ),
    "旅行规划": (
        "行程", "目的地", "景点", "交通", "住宿", "酒店", "航班", "车次", "出发", "返程",
        "门票", "旅行", "旅游", "天数",
    ),
    "保单/证件管理": (
        "保单", "证件", "保险", "保额", "保费", "生效", "到期", "有效期", "签发", "持有人",
        "护照", "驾照", "续保",
    ),
    "租房买房对比": (
        "房源", "租金", "房价", "面积", "户型", "朝向", "楼层", "小区", "月供", "首付",
        "物业费", "通勤", "买房", "租房", "购房",
    ),
    # 2. 学习与教育
    "学习计划": (
        "学习", "计划", "科目", "课程", "章节", "课时", "复习", "进度", "任务", "打卡",
        "备考", "知识点",
    ),
    "成绩分析": (
        "成绩", "分数", "科目", "考试", "满分", "排名", "平均分", "及格", "班级", "学号",
        "得分", "笔试", "面试",
    ),
    "作业/报名统计": (
        "作业", "提交", "报名", "截止", "人数", "场次", "完成率", "缺交", "补交", "参加",
        "名额", "审核",
    ),
    "问卷调研": (
        "问卷", "题号", "选项", "回答", "评分", "满意度", "受访者", "调研", "意见", "建议",
        "反馈", "单选", "多选",
    ),
    "教师教务管理": (
        "教师", "排课", "教室", "课时", "教务", "班级", "学生", "课程表", "监考", "调课",
        "请假", "授课",
    ),
    # 3. 职场办公
    "销售管理": (
        "订单", "客户", "产品", "销售额", "折扣", "销售员", "成交", "利润", "单价", "退款",
        "退货", "区域", "商机", "回款", "销售渠道",
    ),
    "项目进度": (
        "项目", "任务", "负责人", "里程碑", "进度", "开始", "截止", "风险", "优先级", "工时",
        "交付", "验收", "迭代",
    ),
    "人事考勤": (
        "员工", "部门", "职位", "入职", "离职", "考勤", "出勤", "请假", "加班", "迟到",
        "早退", "工时", "排班", "薪资", "绩效",
    ),
    "会议排班": (
        "会议", "议题", "参会", "主持人", "地点", "会议室", "班次", "排班", "值班", "签到",
        "日程", "纪要",
    ),
    "库存盘点": (
        "库存", "仓库", "盘点", "入库", "出库", "结存", "批次", "库位", "商品", "条码",
        "损耗", "保质期", "补货",
    ),
    "客服工单": (
        "工单", "客服", "投诉", "咨询", "响应", "处理人", "关闭", "问题描述", "回访", "SLA",
        "服务单", "解决",
    ),
    # 4. 商业与经营
    "电商运营": (
        "商品", "店铺", "流量", "访客", "曝光", "点击", "转化率", "加购", "收藏", "下单",
        "客单价", "退款率", "推广", "渠道", "SKU",
    ),
    "门店进销存": (
        "门店", "进货", "销货", "库存", "盘点", "供应商", "进价", "售价", "毛利", "调拨",
        "损耗", "收银",
    ),
    "财务报表": (
        "科目", "资产", "负债", "权益", "成本", "费用", "利润", "现金流", "凭证", "借方",
        "贷方", "预算", "实际", "营业收入",
    ),
    "营销投放": (
        "投放", "广告", "曝光", "点击", "转化", "线索", "获客", "ROI", "CPA", "CPC", "花费",
        "消耗", "活动", "素材", "渠道",
    ),
    "物流跟踪": (
        "运单", "物流", "发货", "签收", "到货", "揽收", "配送", "承运", "运费", "重量",
        "体积", "路线", "时效",
    ),
    "供应商管理": (
        "供应商", "采购", "交期", "准时", "合同", "报价", "资质", "质量", "评分", "对账",
        "付款", "开票", "物料",
    ),
    # 5. 社区与公共服务
    "活动报名": (
        "活动", "报名", "参加", "名额", "场次", "签到", "志愿者", "观众", "联系人", "预约",
        "核销", "参与",
    ),
    "社区登记": (
        "住户", "楼栋", "小区", "门牌", "户籍", "人口", "社区", "志愿", "联系方式", "登记",
        "网格", "低保",
    ),
    "学校/医院管理": (
        "学校", "医院", "学生", "患者", "科室", "医生", "护士", "就诊", "住院", "挂号",
        "班级", "教师", "年级", "病床",
    ),
    "农业记录": (
        "农田", "地块", "作物", "播种", "施肥", "灌溉", "农药", "产量", "亩", "株", "养殖",
        "饲料", "温度", "降雨", "大棚",
    ),
    # 6. 数据分析和决策
    "趋势分析": (
        "趋势", "同比", "环比", "月度", "季度", "年度", "时间序列", "增长率", "走势",
    ),
    "分组汇总": (
        "分组", "汇总", "占比", "均值", "中位数", "合计", "小计", "结构",
    ),
    "异常发现": (
        "异常", "离群", "偏差", "波动", "阈值", "突变", "风险", "超限", "误差",
    ),
    "多方案对比": (
        "方案", "对比", "备选", "成本", "收益", "综合评分", "权重", "可行性", "取舍",
    ),
}

SCENE_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "个人与家庭生活",
        ("记账理财", "家庭采购与库存", "健康管理", "旅行规划", "保单/证件管理", "租房买房对比"),
    ),
    ("学习与教育", ("学习计划", "成绩分析", "作业/报名统计", "问卷调研", "教师教务管理")),
    (
        "职场办公",
        ("销售管理", "项目进度", "人事考勤", "会议排班", "库存盘点", "客服工单"),
    ),
    (
        "商业与经营",
        ("电商运营", "门店进销存", "财务报表", "营销投放", "物流跟踪", "供应商管理"),
    ),
    ("社区与公共服务", ("活动报名", "社区登记", "学校/医院管理", "农业记录")),
    ("数据分析和决策", ("趋势分析", "分组汇总", "异常发现", "多方案对比")),
)

_CATEGORY_BY_SCENE: dict[str, str] = {
    scene: category for category, scenes in SCENE_CATEGORIES for scene in scenes
}


@dataclass(frozen=True)
class Scene:
    """场景库中的一个场景。"""

    category: str
    name: str
    keywords: tuple[str, ...]

    @property
    def full_name(self) -> str:
        return f"{self.category} · {self.name}"


SCENES: tuple[Scene, ...] = tuple(
    Scene(category=category, name=name, keywords=_SCENE_KEYWORDS[name])
    for category, names in SCENE_CATEGORIES
    for name in names
)
_SCENE_BY_FULL_NAME: dict[str, Scene] = {scene.full_name: scene for scene in SCENES}

# 这些词几乎任何数据都有，不能作为“业务场景命中”的主要依据。
_GENERIC_FIELDS = frozenset(
    {
        "日期", "时间", "金额", "数量", "数值", "指标", "类别", "分组", "类型", "状态",
        "名称", "姓名", "编号", "备注", "说明", "id", "name", "date", "time", "amount",
        "value", "type", "status", "count", "total", "no",
    }
)

_TOKEN_DOC_FREQ = Counter(keyword for scene in SCENES for keyword in scene.keywords)

_SENSITIVE_TOKENS = (
    "姓名", "名字", "联系人", "负责人", "手机", "电话", "邮箱", "email", "身份证", "证件号",
    "护照", "住址", "地址", "银行卡", "卡号", "账号", "工号", "学号", "患者", "病历",
    "出生日期", "出生年月", "生日",
)


@dataclass(frozen=True)
class SceneMatch:
    """一个场景与当前数据的匹配结果。"""

    scene: Scene
    score: float
    matched_fields: tuple[str, ...]
    matched_keywords: tuple[str, ...]
    matched_values: tuple[str, ...] = ()
    generic: bool = False
    reason: str = ""

    @property
    def full_name(self) -> str:
        return self.scene.full_name


def scene_by_full_name(full_name: str) -> Scene:
    """按「类别 · 场景」取得场景对象。"""
    if full_name not in _SCENE_BY_FULL_NAME:
        raise KeyError(f"场景不存在：{full_name}")
    return _SCENE_BY_FULL_NAME[full_name]


def _looks_sensitive(column: str) -> bool:
    lowered = str(column).lower()
    return any(token in lowered for token in _SENSITIVE_TOKENS)


def _keyword_weight(keyword: str) -> float:
    """在场景库中越少见的词，权重越高；通用字段词不参与主匹配。"""
    if keyword.lower() in _GENERIC_FIELDS:
        return 0.0
    frequency = _TOKEN_DOC_FREQ.get(keyword, 1)
    return 1.0 + 1.0 / frequency


def _content_index(df: pd.DataFrame, excluded: set[str]) -> list[tuple[str, str]]:
    """缓存低基数、非敏感文本字段的一小段内容，避免逐关键词反复转换。"""
    index: list[tuple[str, str]] = []
    for column in df.columns:
        name = str(column)
        if name in excluded or _looks_sensitive(name):
            continue
        series = df[column]
        if ptypes.is_numeric_dtype(series.dtype) or ptypes.is_datetime64_any_dtype(series.dtype):
            continue
        if series.nunique(dropna=True) > 60:
            continue
        values = series.dropna().astype(str).head(200).str.lower()
        index.append((name, "\x1f".join(values.tolist())))
    return index


def _content_matches(index: list[tuple[str, str]], keyword: str) -> list[str]:
    """在低基数的非敏感文本内容中查找关键词；返回命中字段名。"""
    needle = keyword.lower()
    return [field for field, text in index if needle in text]


def match_scenes(
    df: pd.DataFrame,
    *,
    limit: int = 3,
    excluded_fields: Iterable[str] = (),
) -> list[SceneMatch]:
    """按字段名与少量内容证据匹配最相关的 1-3 个场景。

    仅给出匹配依据，不推断未出现的业务事实；若没有业务关键词命中，
    则按字段结构返回一个“数据分析与决策”兜底场景，并明确标注为结构推荐。
    """
    if limit <= 0:
        return []
    excluded = {str(field) for field in excluded_fields}
    fields = [str(column) for column in df.columns if str(column) not in excluded]
    lowered_fields = [(field, field.lower()) for field in fields]
    content_index = _content_index(df, excluded)

    matches: list[SceneMatch] = []
    for scene in SCENES:
        matched_keywords: list[str] = []
        matched_fields: list[str] = []
        matched_values: list[str] = []
        score = 0.0
        for keyword in scene.keywords:
            weight = _keyword_weight(keyword)
            if weight <= 0:
                continue
            field_hits = [
                field for field, lowered in lowered_fields
                if keyword.lower() in lowered and keyword.lower() not in _GENERIC_FIELDS
            ]
            if field_hits:
                matched_keywords.append(keyword)
                matched_fields.extend(field_hits)
                score += weight * (1.0 + 0.2 * min(len(field_hits) - 1, 3))
                continue
            if df.empty:
                continue
            value_hits = _content_matches(content_index, keyword)
            if value_hits:
                matched_keywords.append(keyword)
                matched_fields.extend(value_hits)
                matched_values.extend(value_hits)
                score += weight * 0.55
        if not matched_keywords:
            continue
        unique_fields = tuple(dict.fromkeys(matched_fields))
        unique_keywords = tuple(dict.fromkeys(matched_keywords))
        parts = [f"字段命中：{'、'.join(f'「{field}」' for field in unique_fields[:6])}"]
        if matched_values:
            value_fields = tuple(dict.fromkeys(matched_values))
            parts.append(f"内容命中：{'、'.join(f'「{field}」' for field in value_fields[:4])}")
        matches.append(
            SceneMatch(
                scene=scene,
                score=round(score, 3),
                matched_fields=unique_fields,
                matched_keywords=unique_keywords,
                matched_values=tuple(dict.fromkeys(matched_values)),
                generic=False,
                reason="；".join(parts),
            )
        )

    matches.sort(key=lambda item: (-item.score, SCENES.index(item.scene)))
    if matches:
        top_score = matches[0].score
        threshold = max(3.5, top_score * 0.4)
        selected = [match for match in matches if match.score >= threshold][:limit]
    else:
        selected = []

    # 业务关键词命中较少或没有命中时，用“结构推荐”补足 1-3 个场景；
    # 这些条目会带上 generic=True 和明确说明，不假装识别出了业务含义。
    if len(selected) < limit:
        used = {match.scene.full_name for match in selected}
        for fallback in _structural_fallbacks(df, excluded):
            if fallback.scene.full_name in used:
                continue
            selected.append(fallback)
            used.add(fallback.scene.full_name)
            if len(selected) >= limit:
                break
    return selected[:limit]


def _structural_fallbacks(df: pd.DataFrame, excluded: set[str] | None = None) -> list[SceneMatch]:
    """仅依据字段类型给出数据分析类兜底场景，最多 3 个。"""
    excluded = excluded or set()
    available = [column for column in df.columns if str(column) not in excluded]
    view = df[available]
    numeric = [
        str(column) for column in view.columns
        if ptypes.is_numeric_dtype(view[column].dtype) and not ptypes.is_bool_dtype(view[column].dtype)
    ]
    date_like: list[str] = []
    for column in view.columns:
        series = view[column]
        name = str(column)
        if ptypes.is_datetime64_any_dtype(series.dtype):
            date_like.append(name)
        elif any(token in name.lower() for token in ("日期", "时间", "date", "time")):
            date_like.append(name)
    category_like = [
        str(column) for column in suggest_group_columns(view, limit=3)
        if str(column) not in numeric and str(column) not in date_like
    ]
    if not category_like:
        category_like = [
            str(column) for column in view.columns
            if str(column) not in numeric
            and str(column) not in date_like
            and not _looks_sensitive(str(column))
            and not ptypes.is_bool_dtype(view[column].dtype)
            and 2 <= view[column].nunique(dropna=True) <= 50
        ]

    candidates: list[tuple[str, str, tuple[str, ...]]] = []
    if date_like and numeric:
        candidates.append(
            (
                "趋势分析",
                f"字段结构：日期类字段「{date_like[0]}」+ 数值字段「{numeric[0]}」",
                tuple([date_like[0], numeric[0]]),
            )
        )
    if category_like and numeric:
        candidates.append(
            (
                "分组汇总",
                f"字段结构：分类字段「{category_like[0]}」+ 数值字段「{numeric[0]}」",
                tuple([category_like[0], numeric[0]]),
            )
        )
    if numeric and len(numeric) >= 2:
        candidates.append(
            (
                "异常发现",
                f"字段结构：{len(numeric)} 个数值字段，可做 IQR 异常筛查",
                tuple(numeric[:2]),
            )
        )
    elif numeric:
        candidates.append(("异常发现", f"字段结构：数值字段「{numeric[0]}」", tuple(numeric[:1])))
    if not candidates:
        if category_like:
            candidates.append(
                ("分组汇总", f"字段结构：分类字段「{category_like[0]}」", tuple(category_like[:1]))
            )
        else:
            candidates.append(
                (
                    "分组汇总",
                    "未检测到明确的数值、日期或低基数分类字段；建议先做质量核查与频次统计",
                    tuple(),
                )
            )

    results: list[SceneMatch] = []
    for name, basis, fields in candidates[:3]:
        scene = scene_by_full_name(f"数据分析和决策 · {name}")
        results.append(
            SceneMatch(
                scene=scene,
                score=0.0,
                matched_fields=fields,
                matched_keywords=(),
                generic=True,
                reason=f"未命中业务专属关键词，按{basis}给出结构推荐，需你确认是否符合目标。",
            )
        )
    return results


def scene_library_rows() -> list[dict[str, str]]:
    """供测试/界面校验使用的扁平场景库。"""
    return [
        {"类别": scene.category, "场景": scene.name, "类别·场景": scene.full_name}
        for scene in SCENES
    ]
