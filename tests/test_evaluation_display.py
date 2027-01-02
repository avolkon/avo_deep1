"""Тесты форматирования вывода примеров."""

from avo_deep1.preprocessing import format_display_text


def test_format_display_text_no_ellipsis_when_short():
    assert format_display_text("abc", 10) == "abc"


def test_format_display_text_ellipsis_when_long():
    s = format_display_text("a" * 20, 5)
    assert s.endswith("...")
    assert len(s) == 8