"""数据清洗测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.api import types as ptypes

from tableflow.cleaning import (
    add_calculated_column,
    clean_text_columns,
    convert_column_types,
    drop_columns,
    drop_duplicates,
    drop_missing_rows,
    fill_missing,
    rename_column,
)


@pytest.fixture()
def base_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "姓名": [" 张三 ", "李四", "", "李四", "王五"],
            "部门": ["销售部", "技术部", "销售部", "技术部", "销售部"],
            "销售额": [100.0, 200.0, np.nan, 200.0, 300.0],
            "利润": [10.0, np.nan, 30.0, 20.0, np.nan],
            "日期": ["2025-01-01", "2025-01-02", "bad", "2025-01-02", "2025-01-05"],
        }
    )


class TestMissingValues:
    def test_drop_missing_rows(self, base_df):
        before = base_df.copy(deep=True)
        result = drop_missing_rows(base_df, ["利润"])
        assert result.changed is True
        assert len(result.df) == 3
        assert result.df["姓名"].tolist() == [" 张三 ", "", "李四"]
        assert list(result.df.index) == [0, 1, 2]
        assert "已删除 2 行" in result.message
        pd.testing.assert_frame_equal(base_df, before)

    def test_drop_missing_no_missing_is_unchanged(self, base_df):
        result = drop_missing_rows(base_df, ["部门"])
        assert result.changed is False
        assert len(result.df) == len(base_df)
        assert "未删除" in result.message

    def test_drop_missing_requires_columns(self, base_df):
        with pytest.raises(ValueError, match="请至少选择一个字段"):
            drop_missing_rows(base_df, [])
        with pytest.raises(ValueError, match="字段不存在"):
            drop_missing_rows(base_df, ["不存在"])

    def test_fill_mean_and_median(self, base_df):
        mean_result = fill_missing(base_df, ["销售额"], "mean")
        assert mean_result.changed is True
        assert mean_result.df.loc[2, "销售额"] == 200.0
        assert "均值" in mean_result.message and "1" in mean_result.message

        median_result = fill_missing(base_df, ["利润"], "median")
        assert median_result.changed is True
        assert median_result.df.loc[[1, 4], "利润"].tolist() == [20.0, 20.0]
        assert base_df.loc[1, "利润"] != base_df.loc[1, "利润"]  # 原数据仍是 NaN

    def test_fill_mean_skips_non_numeric(self, base_df):
        result = fill_missing(base_df, ["部门", "销售额"], "mean")
        assert result.changed is True
        assert result.df.loc[2, "销售额"] == 200.0
        assert result.df["部门"].tolist() == base_df["部门"].tolist()
        assert "不是数值列" in result.message

    def test_fill_mean_only_text_raises(self):
        text_missing = pd.DataFrame(
            {"部门": ["销售部", None], "备注": [None, "x"], "日期": ["2025-01-01", "bad"]}
        )
        with pytest.raises(ValueError, match="只支持数值字段"):
            fill_missing(text_missing, ["部门"], "mean")
        with pytest.raises(ValueError, match="只支持数值字段"):
            fill_missing(text_missing, ["部门", "备注", "日期"], "median")

    def test_fill_mode(self):
        df = pd.DataFrame({"部门": ["A", "B", "A", None], "空列": [None, None, None, None]})
        result = fill_missing(df, ["部门", "空列"], "mode")
        assert result.changed is True
        assert result.df.loc[3, "部门"] == "A"
        assert result.df["空列"].isna().all()
        assert "已使用众数填充 1" in result.message
        assert "未填充" in result.message

        all_empty = pd.DataFrame({"a": [None, None]})
        unchanged = fill_missing(all_empty, ["a"], "mode")
        assert unchanged.changed is False
        assert "无法计算众数" in unchanged.message

    def test_fill_constant_numeric_and_text(self, base_df):
        result = fill_missing(base_df, ["销售额"], "constant", "0")
        assert result.changed is True
        assert result.df.loc[2, "销售额"] == 0.0
        assert "常量「0」" in result.message

        text_df = pd.DataFrame({"备注": ["a", None, "c"], "部门": ["A", None, "B"]})
        text_result = fill_missing(text_df, ["备注", "部门"], "constant", "未知")
        assert text_result.df.loc[1, "备注"] == "未知"
        assert text_result.df.loc[1, "部门"] == "未知"

    def test_fill_constant_validation(self, base_df):
        with pytest.raises(ValueError, match="不能为空"):
            fill_missing(base_df, ["销售额"], "constant", "   ")
        with pytest.raises(ValueError, match="必须是数字"):
            fill_missing(base_df, ["销售额"], "constant", "未知")
        with pytest.raises(ValueError, match="不支持的填充方式"):
            fill_missing(base_df, ["销售额"], "magic")
        with pytest.raises(ValueError, match="请至少选择一个字段"):
            fill_missing(base_df, [], "mean")

    def test_fill_no_missing_is_unchanged(self, base_df):
        result = fill_missing(base_df, ["部门"], "mode")
        assert result.changed is False
        assert "无需填充" in result.message


class TestDuplicates:
    @pytest.fixture()
    def dup_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "客户": ["甲", "乙", "甲", "丙", "甲"],
                "金额": [100, 200, 100, 300, 500],
            }
        )

    def test_drop_duplicates_full_row(self, dup_df):
        before = dup_df.copy(deep=True)
        result = drop_duplicates(dup_df)
        assert result.changed is True
        assert len(result.df) == 4
        assert result.df["金额"].tolist() == [100, 200, 300, 500]
        assert "已按全部字段删除 1 行" in result.message
        assert "首次" in result.message
        pd.testing.assert_frame_equal(dup_df, before)

    def test_drop_duplicates_subset_keep_last(self, dup_df):
        result = drop_duplicates(dup_df, subset=["客户"], keep="last")
        assert result.changed is True
        assert result.df["金额"].tolist() == [200, 300, 500]
        assert "保留末次" in result.message
        assert "「客户」" in result.message

    def test_drop_duplicates_empty_subset_means_all(self, dup_df):
        result = drop_duplicates(dup_df, subset=[])
        assert len(result.df) == 4

    def test_no_duplicates(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = drop_duplicates(df)
        assert result.changed is False
        assert "没有发现重复行" in result.message

    def test_validation(self, dup_df):
        with pytest.raises(ValueError, match="keep"):
            drop_duplicates(dup_df, keep="middle")
        with pytest.raises(ValueError, match="字段不存在"):
            drop_duplicates(dup_df, subset=["缺失"])


class TestTextCleaning:
    def test_clean_text(self, base_df):
        before = base_df.copy(deep=True)
        result = clean_text_columns(base_df, ["姓名"])
        assert result.changed is True
        values = result.df["姓名"].tolist()
        assert values[0] == "张三"
        assert pd.isna(values[2])
        assert values[1] == "李四"
        assert isinstance(result.df["姓名"].dtype, pd.StringDtype)
        assert "已清理" in result.message and "姓名" in result.message
        pd.testing.assert_frame_equal(base_df, before)

    def test_clean_text_collapses_inner_whitespace(self):
        df = pd.DataFrame({"备注": ["  a   b  ", "\t多 空白\n"]})
        result = clean_text_columns(df, ["备注"])
        assert result.df["备注"].tolist() == ["a b", "多 空白"]
        again = clean_text_columns(result.df, ["备注"])
        assert again.changed is False
        assert "无需清理" in again.message

    def test_clean_text_only_blank_and_noop(self):
        df = pd.DataFrame({"备注": ["  ", "正常"]})
        result = clean_text_columns(df, ["备注"])
        assert result.changed is True
        assert pd.isna(result.df.loc[0, "备注"])
        plain = pd.DataFrame({"备注": ["正常", "无变化"]})
        unchanged = clean_text_columns(plain, ["备注"])
        assert unchanged.changed is False

    def test_clean_text_rejects_non_text(self, base_df):
        with pytest.raises(ValueError, match="只适用于文本字段"):
            clean_text_columns(base_df, ["销售额"])
        with pytest.raises(ValueError, match="请至少选择一个字段"):
            clean_text_columns(base_df, [])


class TestTypeConversion:
    @pytest.fixture()
    def typed_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "数字文本": ["1", "2.5", "bad", None],
                "整数文本": ["1", "2", "3", None],
                "小数": [1.25, 2.5, 3.75, 4.0],
                "日期文本": ["2025-01-01", "2025-01-02", "x", None],
                "文本列": ["a", "b", "c", "d"],
            }
        )

    def test_convert_to_float(self, typed_df):
        result = convert_column_types(typed_df, ["数字文本"], "float")
        assert result.changed is True
        assert result.df["数字文本"].tolist()[0:2] == [1.0, 2.5]
        assert pd.isna(result.df.loc[2, "数字文本"])
        assert pd.isna(result.df.loc[3, "数字文本"])
        assert result.df["数字文本"].dtype == "float64"
        assert "1 个无法解析" in result.message
        assert typed_df.loc[0, "数字文本"] == "1"

    def test_convert_to_int(self, typed_df):
        result = convert_column_types(typed_df, ["整数文本"], "int")
        assert result.changed is True
        assert str(result.df["整数文本"].dtype) == "Int64"
        assert result.df["整数文本"].tolist()[:3] == [1, 2, 3]
        assert pd.isna(result.df.loc[3, "整数文本"])
        assert "整数类型" in result.message

    def test_convert_to_int_rejects_fractions(self, typed_df):
        with pytest.raises(ValueError, match="非整数值"):
            convert_column_types(typed_df, ["数字文本"], "int")

    def test_convert_to_text(self, typed_df):
        result = convert_column_types(typed_df, ["小数"], "text")
        assert result.changed is True
        assert result.df["小数"].tolist() == ["1.25", "2.5", "3.75", "4.0"]
        assert ptypes.is_string_dtype(result.df["小数"].dtype)

    def test_convert_to_datetime(self, typed_df):
        result = convert_column_types(typed_df, ["日期文本"], "datetime")
        assert result.changed is True
        assert ptypes.is_datetime64_any_dtype(result.df["日期文本"].dtype)
        assert pd.isna(result.df.loc[2, "日期文本"])
        assert result.df.loc[0, "日期文本"] == pd.Timestamp("2025-01-01")
        assert "1 个无法解析" in result.message

    def test_convert_noop(self, typed_df):
        result = convert_column_types(typed_df, ["小数"], "float")
        assert result.changed is False
        assert "无需转换" in result.message

    def test_convert_validation(self, typed_df):
        with pytest.raises(ValueError, match="不支持的目标类型"):
            convert_column_types(typed_df, ["文本列"], "bool")
        with pytest.raises(ValueError, match="请至少选择一个字段"):
            convert_column_types(typed_df, [], "float")
        with pytest.raises(ValueError, match="字段不存在"):
            convert_column_types(typed_df, ["缺失"], "float")


class TestColumnManagement:
    def test_rename_column(self, base_df):
        before = base_df.copy(deep=True)
        result = rename_column(base_df, "部门", "  事业部  ")
        assert result.changed is True
        assert "事业部" in result.df.columns and "部门" not in result.df.columns
        assert "重命名为「事业部」" in result.message
        pd.testing.assert_frame_equal(base_df, before)

    def test_rename_validation_and_noop(self, base_df):
        with pytest.raises(ValueError, match="不能为空"):
            rename_column(base_df, "部门", "   ")
        with pytest.raises(ValueError, match="已存在"):
            rename_column(base_df, "部门", "姓名")
        unchanged = rename_column(base_df, "部门", "部门")
        assert unchanged.changed is False
        with pytest.raises(ValueError, match="字段不存在"):
            rename_column(base_df, "不存在", "新名")

    def test_drop_columns(self, base_df):
        before = base_df.copy(deep=True)
        result = drop_columns(base_df, ["利润", "日期"])
        assert result.changed is True
        assert list(result.df.columns) == ["姓名", "部门", "销售额"]
        assert "已删除 「利润」、「日期」" in result.message
        assert "当前保留 3 个字段" in result.message
        pd.testing.assert_frame_equal(base_df, before)

    def test_drop_columns_validation(self, base_df):
        with pytest.raises(ValueError, match="至少需要保留一列"):
            drop_columns(base_df, list(base_df.columns))
        with pytest.raises(ValueError, match="请至少选择一个字段"):
            drop_columns(base_df, [])
        with pytest.raises(ValueError, match="字段不存在"):
            drop_columns(base_df, ["不存在"])


class TestCalculatedColumn:
    @pytest.fixture()
    def calc_df(self) -> pd.DataFrame:
        return pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 0.0, 5.0], "文本": ["x", "y", "z"]})

    def test_add_two_columns(self, calc_df):
        before = calc_df.copy(deep=True)
        result = add_calculated_column(calc_df, "合计", "a", "add", right_col="b", decimals=1)
        assert result.changed is True
        assert result.df["合计"].tolist() == [11.0, 2.0, 8.0]
        assert list(result.df.columns) == ["a", "b", "文本", "合计"]
        assert "已创建计算列「合计」" in result.message
        assert "保留 1 位小数" in result.message
        pd.testing.assert_frame_equal(calc_df, before)

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            ("sub", [-9.0, 2.0, -2.0]),
            ("mul", [10.0, 0.0, 15.0]),
        ],
    )
    def test_other_operators(self, calc_df, operator, expected):
        result = add_calculated_column(calc_df, "结果", "a", operator, right_col="b")
        assert result.df["结果"].tolist() == expected

    def test_division_by_zero_becomes_missing(self, calc_df):
        result = add_calculated_column(calc_df, "比值", "a", "div", right_col="b")
        values = result.df["比值"].tolist()
        assert values[0] == pytest.approx(0.1)
        assert pd.isna(values[1])
        assert values[2] == pytest.approx(0.6)
        assert "除数为 0" in result.message

    def test_constant_operand(self, calc_df):
        result = add_calculated_column(calc_df, "翻倍", "a", "mul", right_value=2, decimals=2)
        assert result.df["翻倍"].tolist() == [2.0, 4.0, 6.0]
        assert "常数 2" in result.message
        div_zero = add_calculated_column(calc_df, "除以零", "a", "div", right_value=0)
        assert div_zero.df["除以零"].isna().all()

    def test_calc_validation(self, calc_df):
        with pytest.raises(ValueError, match="名称不能为空"):
            add_calculated_column(calc_df, "  ", "a", "add", right_col="b")
        with pytest.raises(ValueError, match="已存在"):
            add_calculated_column(calc_df, "a", "a", "add", right_col="b")
        with pytest.raises(ValueError, match="不是数值类型"):
            add_calculated_column(calc_df, "新列", "文本", "add", right_col="b")
        with pytest.raises(ValueError, match="不是数值类型"):
            add_calculated_column(calc_df, "新列", "a", "add", right_col="文本")
        with pytest.raises(ValueError, match="不支持的运算符"):
            add_calculated_column(calc_df, "新列", "a", "pow", right_col="b")
        with pytest.raises(ValueError, match="右操作数"):
            add_calculated_column(calc_df, "新列", "a", "add")
        with pytest.raises(ValueError, match="小数位数"):
            add_calculated_column(calc_df, "新列", "a", "add", right_col="b", decimals=9)
        with pytest.raises(ValueError, match="字段不存在"):
            add_calculated_column(calc_df, "新列", "a", "add", right_col="缺失")
        with pytest.raises(ValueError, match="字段不存在"):
            add_calculated_column(calc_df, "新列", "缺失", "add", right_col="b")
