"""文件解析与导出测试。"""

from __future__ import annotations

import codecs
import io

import pandas as pd
import pytest
from openpyxl import load_workbook

from tableflow import file_io
from tableflow.file_io import (
    TableParseError,
    dataframe_to_csv_bytes,
    dataframes_to_excel_bytes,
    decode_text,
    detect_delimiter,
    detect_text_encoding,
    normalize_columns,
    parse_table_bytes,
)


def make_xlsx(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


class TestDecodeAndDelimiter:
    def test_utf8_sig(self):
        raw = codecs.BOM_UTF8 + "姓名,分数\n张三,90\n".encode("utf-8")
        assert decode_text(raw).startswith("姓名,分数")

    def test_gb18030(self):
        raw = "姓名,城市\n李四,成都\n".encode("gb18030")
        assert "李四" in decode_text(raw)

    def test_utf16_with_bom(self):
        raw = "列一\t列二\n1\t2\n".encode("utf-16")
        assert "列一" in decode_text(raw)

    def test_empty(self):
        with pytest.raises(TableParseError):
            decode_text(b"")

    def test_detect_text_encoding(self):
        assert detect_text_encoding(codecs.BOM_UTF8 + "姓名,分数\n".encode("utf-8")) == "utf-8-sig"
        assert detect_text_encoding("姓名,城市\n李四,成都\n".encode("gb18030")) == "gb18030"
        assert detect_text_encoding("列一\t列二\n1\t2\n".encode("utf-16")) == "utf-16"
        with pytest.raises(TableParseError):
            detect_text_encoding(b"")

    @pytest.mark.parametrize(
        ("text", "suffix", "expected"),
        [
            ("a,b\n1,2\n", ".csv", ","),
            ("a;b\n1;2\n", ".csv", ";"),
            ("a\tb\n1\t2\n", ".csv", "\t"),
            ("a|b\n1|2\n", ".csv", "|"),
            ("a\tb\n1\t2\n", ".tsv", "\t"),
            ("single\nvalue\n", ".csv", ","),
        ],
    )
    def test_detect_delimiter(self, text, suffix, expected):
        assert detect_delimiter(text, suffix) == expected


class TestColumns:
    def test_normalize(self):
        assert normalize_columns([" 姓名 ", "姓名", "", "Unnamed: 3", "a  b"]) == [
            "姓名",
            "姓名_2",
            "未命名列_3",
            "未命名列_4",
            "a b",
        ]


class TestParseCsv:
    def test_reads_bom_csv_and_cleans_blank_lines(self):
        data = codecs.BOM_UTF8 + "姓名,分数\n张三,90\n\n李四,85\n   \n".encode("utf-8")
        sheets = parse_table_bytes(data, "成绩.csv")
        assert list(sheets) == ["数据"]
        df = sheets["数据"]
        assert list(df.columns) == ["姓名", "分数"]
        assert len(df) == 2
        assert df["姓名"].tolist() == ["张三", "李四"]
        assert df["分数"].tolist() == [90, 85]

    def test_semicolon_and_tsv(self):
        df = parse_table_bytes("name;score\nA;1\nB;2\n".encode(), "a.csv")["数据"]
        assert list(df.columns) == ["name", "score"]
        assert len(df) == 2
        tsv = parse_table_bytes("城市\t销量\n上海\t10\n".encode(), "a.tsv")["数据"]
        assert list(tsv.columns) == ["城市", "销量"]
        assert int(tsv.loc[0, "销量"]) == 10

    def test_renames_duplicate_and_unnamed_columns(self):
        data = " a , a ,\n1,2,3\n".encode("utf-8")
        df = parse_table_bytes(data, "x.csv")["数据"]
        # pandas 会把重名表头先改写为 “a .1”，这里只要求最终列名唯一、无名列被补全。
        assert list(df.columns) == ["a", "a .1", "未命名列_3"]
        assert len(set(df.columns)) == 3

    def test_row_limit(self):
        data = "a,b\n1,2\n3,4\n5,6\n".encode()
        with pytest.raises(TableParseError, match="超过当前上限"):
            parse_table_bytes(data, "x.csv", max_rows=2)
        df = parse_table_bytes("a,b\n1,2\n3,4\n".encode(), "x.csv", max_rows=2)["数据"]
        assert len(df) == 2

    def test_header_only_is_rejected(self):
        with pytest.raises(TableParseError):
            parse_table_bytes("a,b\n".encode(), "x.csv")
        with pytest.raises(TableParseError):
            parse_table_bytes(b"\xef\xbb\xbf\n\n", "x.csv")

    def test_empty_and_unsupported(self):
        with pytest.raises(TableParseError, match="为空"):
            parse_table_bytes(b"", "x.csv")
        with pytest.raises(TableParseError, match="仅支持"):
            parse_table_bytes(b"a,b\n1,2\n", "x.json")
        with pytest.raises(TableParseError, match="仅支持"):
            parse_table_bytes(b"a,b\n1,2\n", "x.xls")


class TestParseExcel:
    def test_multiple_sheets_skip_empty(self):
        data = make_xlsx(
            {
                "一月": pd.DataFrame({"产品": ["A", "B"], "销量": [10, 20]}),
                "空表": pd.DataFrame({"产品": [], "销量": []}),
                "二月": pd.DataFrame({"产品": ["C"], "销量": [5]}),
            }
        )
        sheets = parse_table_bytes(data, "book.xlsx")
        assert list(sheets) == ["一月", "二月"]
        assert sheets["一月"].shape == (2, 2)
        assert sheets["二月"]["产品"].tolist() == ["C"]

    def test_corrupt_excel(self):
        with pytest.raises(TableParseError, match="Excel"):
            parse_table_bytes(b"not an excel file", "bad.xlsx")

    def test_workbook_without_data(self):
        data = make_xlsx({"空表": pd.DataFrame({"a": []})})
        with pytest.raises(TableParseError, match="没有找到"):
            parse_table_bytes(data, "empty.xlsx")


class TestSampleDataFiles:
    def test_samples_exist_and_have_expected_issues_for_demo(self):
        from tableflow.samples import SAMPLE_DATASETS, load_sample_data

        sales = load_sample_data("sales")
        hr = load_sample_data("hr")
        assert sales.shape == (64, 14)
        assert hr.shape == (37, 11)
        assert int(sales.duplicated().sum()) == 2
        assert int(hr.duplicated().sum()) == 1
        assert int(sales.isna().sum().sum()) > 0
        assert set(SAMPLE_DATASETS) == {"sales", "hr"}
        with pytest.raises(KeyError):
            load_sample_data("missing")

    def test_sample_csv_roundtrip(self):
        from tableflow.samples import SAMPLE_DIR

        data = (SAMPLE_DIR / "sales_orders.csv").read_bytes()
        assert data.startswith(codecs.BOM_UTF8)
        df = parse_table_bytes(data, "sales_orders.csv")["数据"]
        assert "销售额" in df.columns


class TestExport:
    def test_csv_bytes_has_bom_and_roundtrip(self):
        df = pd.DataFrame({"名称": ["甲", "乙"], "数值": [1.5, 2.5]})
        raw = dataframe_to_csv_bytes(df)
        assert raw.startswith(codecs.BOM_UTF8)
        back = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
        pd.testing.assert_frame_equal(back, df)

    def test_excel_roundtrip_and_styling(self):
        df = pd.DataFrame({"名称": ["甲", "乙"], "数值": [1.5, 2.5]})
        notes = pd.DataFrame({"说明": ["含\x01控制字符"]})
        raw = dataframes_to_excel_bytes({"当前数据": df, "bad/name:?" * 5: notes, "bad_name__" * 5: notes})
        workbook = load_workbook(io.BytesIO(raw))
        assert len(workbook.sheetnames) == 3
        assert all(len(name) <= 31 for name in workbook.sheetnames)
        assert workbook.sheetnames[0] == "当前数据"
        sheet = workbook["当前数据"]
        assert sheet.freeze_panes == "A2"
        assert sheet["A1"].font.bold is True
        assert str(sheet["A1"].fill.fgColor.rgb).endswith("4F46E5")
        assert [cell.value for cell in sheet[2]] == ["甲", 1.5]
        sanitized_notes = workbook[workbook.sheetnames[1]]
        assert sanitized_notes["A2"].value == "含控制字符"

    def test_excel_unique_sheet_names(self):
        df = pd.DataFrame({"a": [1]})
        raw = dataframes_to_excel_bytes({"a/b": df, "a:b": df, "a?b": df})
        workbook = load_workbook(io.BytesIO(raw))
        assert workbook.sheetnames == ["a_b", "a_b_2", "a_b_3"]

    def test_excel_timezone_and_nan(self):
        df = pd.DataFrame(
            {
                "时间": [pd.Timestamp("2025-01-01 08:00", tz="Asia/Shanghai")],
                "空值": [float("nan")],
            }
        )
        raw = dataframes_to_excel_bytes({"时区": df})
        workbook = load_workbook(io.BytesIO(raw))
        value = workbook["时区"]["A2"].value
        assert value.year == 2025 and value.tzinfo is None
        assert workbook["时区"]["B2"].value is None

    def test_excel_row_limit(self, monkeypatch):
        monkeypatch.setattr(file_io, "EXCEL_ROW_LIMIT", 2)
        frame = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(ValueError, match="Excel 导出上限"):
            dataframes_to_excel_bytes({"数据": frame})
        with pytest.raises(ValueError, match="没有可导出"):
            dataframes_to_excel_bytes({})

    def test_empty_dataframe_exports_headers(self):
        frame = pd.DataFrame({"名称": pd.Series(dtype="object"), "数值": pd.Series(dtype="float64")})
        raw = dataframes_to_excel_bytes({"空结果": frame})
        workbook = load_workbook(io.BytesIO(raw))
        assert [cell.value for cell in workbook["空结果"][1]] == ["名称", "数值"]
        assert workbook["空结果"].max_row == 1
