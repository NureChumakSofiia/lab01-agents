from agent.environment import (
    lookup_stride_category,
    get_violated_property
)


def test_existing_category():
    assert lookup_stride_category("Spoofing").startswith("spoofing:")


def test_normalization():
    assert (
        lookup_stride_category("  INFORMATION   DISCLOSURE  ")
        == lookup_stride_category("information disclosure")
    )


def test_unknown_category():
    assert lookup_stride_category("Unknown").startswith("NOT_FOUND")


def test_violated_property():
    assert "Цілісність" in get_violated_property("Tampering")


def test_unknown_property():
    assert get_violated_property("Unknown").startswith("NOT_FOUND")