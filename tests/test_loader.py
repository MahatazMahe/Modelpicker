"""Tests for modelpicker/loader.py

Each test builds a tiny CSV in memory, loads it, and checks one behaviour.
"""

import io

import pytest

from modelpicker.loader import DataLoadError, detect_delimiter, load_csv


def as_file(text: str, encoding: str = "utf-8") -> io.BytesIO:
    """Pretend to be an uploaded file."""
    return io.BytesIO(text.encode(encoding))


def test_loads_a_normal_csv():
    loaded = load_csv(as_file("a,b\n1,2\n3,4\n"))
    assert loaded.df.shape == (2, 2)
    assert loaded.delimiter == ","
    assert loaded.encoding == "utf-8"


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_detects_each_delimiter(sep):
    text = sep.join(["a", "b", "c"]) + "\n" + sep.join(["1", "2", "3"]) + "\n"
    assert detect_delimiter(text) == sep
    assert load_csv(as_file(text)).df.shape == (1, 3)


def test_single_column_file_falls_back_to_comma():
    loaded = load_csv(as_file("name\nAli\nSara\n"))
    assert loaded.df.shape == (2, 1)


def test_removes_excel_bom():
    loaded = load_csv(as_file("a,b\n1,2\n", encoding="utf-8-sig"))
    assert list(loaded.df.columns) == ["a", "b"]  # not "﻿a"


def test_reads_latin1_file():
    loaded = load_csv(as_file("city,x\nZürich,1\n", encoding="latin-1"))
    assert loaded.encoding == "latin-1"
    assert loaded.df["city"].iloc[0] == "Zürich"


def test_strips_spaces_from_column_names():
    loaded = load_csv(as_file(" age , name \n1,x\n"))
    assert list(loaded.df.columns) == ["age", "name"]


def test_extra_missing_markers_become_nan():
    loaded = load_csv(as_file("a,b\n?,1\n-,2\n--,3\n5,4\n"))
    assert loaded.df["a"].isna().sum() == 3


def test_reads_from_a_file_path(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n")
    assert load_csv(path).df.shape == (1, 2)


def test_empty_file_gives_friendly_error():
    with pytest.raises(DataLoadError, match="empty"):
        load_csv(as_file(""))


def test_header_only_file_gives_friendly_error():
    with pytest.raises(DataLoadError, match="no data rows"):
        load_csv(as_file("a,b,c\n"))


def test_missing_file_gives_friendly_error(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        load_csv(tmp_path / "nope.csv")


def test_too_large_file_is_rejected():
    big = as_file("a\n" + "1\n" * 10)
    with pytest.raises(DataLoadError, match="larger than"):
        load_csv(big, max_mb=0)


def test_uploaded_file_can_be_read_twice():
    """Streamlit reruns the script, so the file object must be rewound."""
    f = as_file("a,b\n1,2\n")
    load_csv(f)
    assert load_csv(f).df.shape == (1, 2)
