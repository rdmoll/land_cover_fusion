import numpy as np
import pytest
import rasterio

from lcf.cli import main
from lcf.config import load_config


@pytest.mark.parametrize("name", ["dayton", "melbourne"])
def test_lcf_grid_writes_empty_cog_on_the_right_grid(repo, tmp_path, monkeypatch, name):
    monkeypatch.chdir(repo)  # configs use repo-relative paths
    out = tmp_path / f"{name}.tif"
    assert main(["grid", "--config", f"configs/{name}.yaml", "--output", str(out)]) == 0
    expected = load_config(repo / f"configs/{name}.yaml", base_dir=repo).grid()
    with rasterio.open(out) as src:
        assert src.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"
        assert src.crs == expected.crs
        assert src.transform == expected.transform
        assert (src.width, src.height) == (expected.width, expected.height)
        assert src.dtypes == ("uint8",)
        assert src.nodata == 0
        assert 71 in src.colormap(1)
        assert not np.any(src.read(1))
