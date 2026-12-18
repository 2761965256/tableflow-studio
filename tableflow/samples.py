"""内置示例数据集。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .file_io import parse_table_bytes

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"

SAMPLE_DATASETS: dict[str, dict[str, str]] = {
    "sales": {
        "title": "销售订单示例",
        "button": "销售订单示例",
        "filename": "sales_orders.csv",
        "description": "2025 年上半年 60 笔订单，覆盖 5 大区域、4 类产品；内置少量缺失值、重复行与多余空格，适合体验数据体检和清洗。",
        "hint": "64 行 × 14 列 · 含缺失 / 重复 / 空格",
        "icon": ":material/shopping_bag:",
    },
    "hr": {
        "title": "员工绩效示例",
        "button": "员工绩效示例",
        "filename": "employee_performance.csv",
        "description": "36 名员工的人效与绩效数据，覆盖 5 个部门、4 个职级；适合体验分组对比、完成率分布和晋升分析。",
        "hint": "37 行 × 11 列 · 含缺失 / 重复 / 空格",
        "icon": ":material/groups:",
    },
}


def load_sample_data(sample_key: str) -> pd.DataFrame:
    """读取并解析内置示例数据集。"""
    if sample_key not in SAMPLE_DATASETS:
        raise KeyError(f"未知的示例数据集：{sample_key}")
    meta = SAMPLE_DATASETS[sample_key]
    path = SAMPLE_DIR / meta["filename"]
    sheets = parse_table_bytes(path.read_bytes(), path.name)
    return next(iter(sheets.values())).copy(deep=True)
