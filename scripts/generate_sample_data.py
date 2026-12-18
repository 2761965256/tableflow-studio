"""生成内置示例数据（结果已提交到 sample_data/，通常无需重新运行）。

运行：python scripts/generate_sample_data.py
"""

from __future__ import annotations

import calendar
import csv
import random
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "sample_data"

REGION_CITIES = {
    "华东": ["上海", "杭州", "南京"],
    "华北": ["北京", "天津"],
    "华南": ["广州", "深圳"],
    "西南": ["成都", "重庆"],
    "华中": ["武汉", "长沙"],
}
REGION_WEIGHTS = [28, 22, 20, 16, 14]

PRODUCTS = {
    "办公用品": {
        "人体工学椅": 899,
        "升降办公桌": 1599,
        "激光打印机": 1299,
        "碎纸机": 499,
        "文具套装": 89,
    },
    "数码产品": {
        "无线降噪耳机": 799,
        "机械键盘": 459,
        "4K显示器": 2299,
        "移动固态硬盘": 699,
        "智能手表": 1299,
    },
    "家居用品": {
        "香薰加湿器": 259,
        "记忆棉枕头": 199,
        "多功能收纳柜": 599,
        "护眼台灯": 349,
        "保温杯": 129,
    },
    "软件服务": {
        "项目管理年费": 3600,
        "云存储扩容包": 899,
        "数据分析插件": 1800,
        "在线协作席位": 680,
        "安全审计服务": 5200,
    },
}
CATEGORY_WEIGHTS = [30, 30, 20, 20]
CATEGORY_PROFIT_MARGIN = {"办公用品": 0.22, "数码产品": 0.18, "家居用品": 0.25, "软件服务": 0.55}
QUANTITY_RANGE = {"办公用品": (1, 8), "数码产品": (1, 4), "家居用品": (1, 8), "软件服务": (1, 3)}
CHANNELS = ["线上", "线下", "经销商"]
CHANNEL_WEIGHTS = [52, 28, 20]
DISCOUNTS = [0.0, 0.05, 0.1, 0.15, 0.2]
DISCOUNT_WEIGHTS = [25, 30, 25, 15, 5]

SURNAMES = ["王", "李", "张", "刘", "陈", "杨", "黄", "赵", "吴", "周", "徐", "孙", "马", "朱", "胡", "郭", "何", "林", "罗", "高", "郑", "梁", "谢", "宋"]
GIVEN_NAMES = ["子涵", "雨桐", "浩然", "思远", "梓萱", "明轩", "欣怡", "嘉豪", "诗涵", "宇辰", "梦琪", "俊杰", "静怡", "博文", "雅婷", "天佑", "若曦", "子墨", "佳宁", "皓轩", "可馨", "一鸣", "晨曦", "语嫣"]
DEPARTMENTS = ["销售部", "市场部", "客户成功部", "产品部", "技术部"]
DEPARTMENT_WEIGHTS = [30, 18, 20, 14, 18]
LEVELS = ["初级", "中级", "高级", "专家"]
LEVEL_WEIGHTS = [30, 40, 22, 8]
CITIES = ["上海", "北京", "深圳", "成都", "杭州"]
CITY_WEIGHTS = [30, 24, 20, 14, 12]


def _month_dates(year: int, month: int, count: int, rng: random.Random) -> list[date]:
    days_in_month = calendar.monthrange(year, month)[1]
    days = sorted(rng.randint(1, days_in_month) for _ in range(count))
    return [date(year, month, day) for day in days]


def build_sales_rows() -> list[dict[str, object]]:
    rng = random.Random(20250628)
    monthly_counts = [8, 9, 10, 11, 11, 13]  # 共 62 个唯一订单，体现逐月增长
    dates: list[date] = []
    for month, count in enumerate(monthly_counts, start=1):
        dates.extend(_month_dates(2025, month, count, rng))

    rows: list[dict[str, object]] = []
    for index, order_date in enumerate(dates, start=1):
        region = rng.choices(list(REGION_CITIES), weights=REGION_WEIGHTS, k=1)[0]
        city = rng.choice(REGION_CITIES[region])
        category = rng.choices(list(PRODUCTS), weights=CATEGORY_WEIGHTS, k=1)[0]
        product = rng.choice(list(PRODUCTS[category]))
        unit_price = PRODUCTS[category][product]
        channel = rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS, k=1)[0]
        low, high = QUANTITY_RANGE[category]
        quantity = rng.randint(low, high)
        discount = rng.choices(DISCOUNTS, weights=DISCOUNT_WEIGHTS, k=1)[0]
        sales = round(quantity * unit_price * (1 - discount), 2)
        margin_factor = rng.uniform(0.82, 1.18)
        profit = round(sales * CATEGORY_PROFIT_MARGIN[category] * margin_factor, 2)
        satisfaction = rng.choices([2, 3, 4, 5], weights=[7, 22, 41, 30], k=1)[0]
        returned = "是" if index in {15, 38, 51, 60} else "否"

        # 人为加入少量数据质量问题，便于体验“数据体检”和“数据清洗”：
        if index in {5, 31}:
            profit = None
        if index in {12, 44, 57}:
            satisfaction = None
        if index == 20:
            channel = None
        if index == 8:
            region = " 华东"
        if index == 33:
            city = "深圳 "
        if index == 40:
            category = "数码产品 "
        if index in {22, 47}:
            quantity = None
            sales = None

        rows.append(
            {
                "订单编号": f"SO-2025-{index:04d}",
                "订单日期": order_date.isoformat(),
                "区域": region,
                "城市": city,
                "产品类别": category,
                "产品名称": product,
                "销售渠道": channel,
                "销售数量": quantity,
                "单价": unit_price,
                "折扣": discount,
                "销售额": sales,
                "利润": profit,
                "客户满意度": satisfaction,
                "是否退货": returned,
            }
        )

    # 追加两行完全重复的数据，演示重复值处理。
    rows.append(dict(rows[4]))
    rows.append(dict(rows[26]))
    return rows


def build_employee_rows() -> list[dict[str, object]]:
    rng = random.Random(20250118)
    used_names: set[str] = set()
    rows: list[dict[str, object]] = []
    for index in range(1, 37):
        while True:
            name = rng.choice(SURNAMES) + rng.choice(GIVEN_NAMES)
            if name not in used_names:
                used_names.add(name)
                break
        department = rng.choices(DEPARTMENTS, weights=DEPARTMENT_WEIGHTS, k=1)[0]
        level = rng.choices(LEVELS, weights=LEVEL_WEIGHTS, k=1)[0]
        city = rng.choices(CITIES, weights=CITY_WEIGHTS, k=1)[0]
        hire_year = rng.randint(2019, 2024)
        hire_month = rng.randint(1, 12)
        hire_day = rng.randint(1, 28)
        level_bonus = {"初级": -2.0, "中级": 0.0, "高级": 3.0, "专家": 7.0}[level]
        department_base = {"销售部": 8.0, "市场部": 5.0, "客户成功部": 5.5, "产品部": 4.5, "技术部": 4.0}[department]
        performance = round(max(1.0, rng.gauss(department_base + level_bonus, 3.0)), 1)
        completion = int(max(62, min(145, round(rng.gauss(98 + level_bonus * 1.8, 12)))))
        customers = max(0, int(round(rng.gauss({"销售部": 12, "市场部": 5, "客户成功部": 11, "产品部": 3, "技术部": 2}[department], 3))))
        score = round(max(2.5, min(5.0, rng.gauss(3.9 + level_bonus * 0.06, 0.45))), 1)
        promoted = "是" if (completion >= 112 and score >= 4.2) else "否"
        if index in {6, 27}:
            score = None
        if index == 18:
            customers = None
        rows.append(
            {
                "员工编号": f"EMP-{index:03d}",
                "姓名": name,
                "部门": department,
                "职级": level,
                "入职日期": f"{hire_year}-{hire_month:02d}-{hire_day:02d}",
                "工作城市": city,
                "月度业绩": performance,
                "客户数": customers,
                "完成率(%)": completion,
                "绩效评分": score,
                "是否晋升": promoted,
            }
        )
    rows[3]["部门"] = rows[3]["部门"] + " "
    rows.append(dict(rows[10]))
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    sales_rows = build_sales_rows()
    employee_rows = build_employee_rows()
    write_csv(SAMPLE_DIR / "sales_orders.csv", sales_rows)
    write_csv(SAMPLE_DIR / "employee_performance.csv", employee_rows)
    print(f"sales_orders.csv        : {len(sales_rows)} 行 × {len(sales_rows[0])} 列")
    print(f"employee_performance.csv: {len(employee_rows)} 行 × {len(employee_rows[0])} 列")


if __name__ == "__main__":
    main()
