from app.environment import (
    get_violated_property,
    lookup_stride_category,
)


def test_lookup_stride_category():
    assert lookup_stride_category("Spoofing").startswith("spoofing:")


def test_get_violated_property():
    assert "Authentication" in get_violated_property("Spoofing")


def test_case_insensitivity():
    assert lookup_stride_category("SPOOFING") == lookup_stride_category("spoofing")


def test_unknown_category():
    assert lookup_stride_category("unknown").startswith("NOT_FOUND")


def test_unknown_property():
    assert get_violated_property("unknown").startswith("NOT_FOUND")
