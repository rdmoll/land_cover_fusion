import numpy as np
import pytest

from lcf.scheme import load_legend_map, load_scheme, parse_scheme


def test_v1_loads(repo):
    s = load_scheme(repo / "schemes/v1.yaml")
    assert s.name == "v1"
    assert s.level1_codes == (10, 20, 30, 40, 50, 60, 70, 80, 90)
    assert all(1 <= c <= 254 for c in s.codes)
    cmap = s.colormap()
    assert cmap[0] == (0, 0, 0, 0) and cmap[255] == (0, 0, 0, 255)


def test_to_level1(repo):
    s = load_scheme(repo / "schemes/v1.yaml")
    labels = np.array([[0, 11, 22], [71, 83, 255]], np.uint8)
    np.testing.assert_array_equal(
        s.to_level1(labels), np.array([[0, 10, 20], [70, 80, 255]], np.uint8)
    )


def test_legacy_map_covers_every_code(repo):
    s = load_scheme(repo / "schemes/v1.yaml")
    lut = load_legend_map(repo / "schemes/v1_to_land_cover_tools.yaml", s)
    assert set(lut[list(s.codes)]) <= {0, 1, 2, 3, 4, 5}
    assert lut[11] == 1 and lut[21] == 2 and lut[71] == 4 and lut[255] == 0


def _raw(classes):
    return {"name": "t", "nodata": 0, "unresolved": 255, "classes": classes}


def _c(code, name=None):
    return {
        "code": code,
        "name": name or f"c{code}",
        "color": "#000000",
        "definition": "x",
    }


def test_rejects_orphan_level2():
    with pytest.raises(ValueError, match="parent"):
        parse_scheme(_raw([_c(10), _c(21)]))


def test_rejects_reserved_and_duplicate_codes():
    with pytest.raises(ValueError):
        parse_scheme(_raw([_c(255)]))
    with pytest.raises(ValueError, match="duplicate"):
        parse_scheme(_raw([_c(10), _c(10, "other")]))
    with pytest.raises(ValueError, match="duplicate"):
        parse_scheme(_raw([_c(10, "a"), _c(20, "a")]))


def test_legend_map_must_be_complete(tmp_path, repo):
    s = load_scheme(repo / "schemes/v1.yaml")
    p = tmp_path / "m.yaml"
    p.write_text("source_scheme: v1\nmap: {0: 0, 10: 1}\n")
    with pytest.raises(ValueError, match="does not map"):
        load_legend_map(p, s)
