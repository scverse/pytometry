import warnings

import anndata
import flowio
import numpy as np
import pandas as pd
import pytest
from anndata_fcs import FCSConversionWarning

from pytometry.io import read_and_merge, read_fcs, read_fcs_batch, write_fcs, write_fcs_batch
from pytometry.pp import _get_spillover

CHANNELS = ["FSC-A", "SSC-A", "FL1-A"]


def _write_fcs(path, n_events: int) -> None:
    data = np.random.default_rng(n_events).random((n_events, 3)) * 1000
    with open(path, "wb") as fh:
        flowio.create_fcs(fh, data.ravel().tolist(), CHANNELS, ["", "", "CD3"])


@pytest.fixture
def fcs_dir(tmp_path):
    _write_fcs(tmp_path / "s2_ctrl.fcs", 30)
    _write_fcs(tmp_path / "s1_stim.FCS", 20)
    (tmp_path / "notes.txt").write_text("not an FCS file")
    return tmp_path


# --------
# read_fcs
# --------


def test_read_fcs(oetjen18_t1):
    adata = read_fcs(oetjen18_t1)
    assert isinstance(adata, anndata.AnnData)
    assert adata.shape == (241552, 20)
    assert adata.obs_names[:3].tolist() == ["0", "1", "2"]
    # markers as var_names, channels without marker keep the channel name
    assert adata.var_names[:8].tolist() == ["FSC-A", "FSC-H", "FSC-W", "SSC-A", "SSC-H", "SSC-W", "CD95", "CD8"]
    assert adata.var_names[-1] == "Time"
    assert adata.var["channel"].iloc[6:8].tolist() == ["R660-A", "R780-A"]
    assert adata.var.columns[0] == "channel"
    assert adata.var["$PnS"].iloc[6] == "CD95"
    assert adata.uns["fcs"]["version"] == "3.0"
    assert "spill" in adata.uns["fcs"]["text"]


def test_read_fcs_no_reindex(oetjen18_t1):
    adata = read_fcs(str(oetjen18_t1), reindex=False)
    assert adata.var_names.tolist() == adata.var["channel"].tolist()
    assert adata.var_names[6:8].tolist() == ["R660-A", "R780-A"]
    np.testing.assert_array_equal(adata.X, read_fcs(oetjen18_t1).X)


def test_read_fcs_offset_arguments(oetjen18_t1):
    adata = read_fcs(oetjen18_t1, ignore_offset_error=True, ignore_offset_discrepancy=True, use_header_offsets=True)
    assert adata.shape == (241552, 20)


def test_read_fcs_reindex_duplicate_and_blank_markers(tmp_path):
    path = tmp_path / "markers.fcs"
    with open(path, "wb") as fh:
        flowio.create_fcs(fh, [1.0, 2.0, 3.0, 4.0], ["FL1-A", "FL2-A", "FL3-A", "FL4-A"], ["CD3", "CD3", " ", ""])
    adata = read_fcs(path)
    assert adata.var_names.tolist() == ["CD3", "CD3-1", "FL3-A", "FL4-A"]
    assert adata.var["channel"].tolist() == ["FL1-A", "FL2-A", "FL3-A", "FL4-A"]


def test_read_fcs_without_markers(tmp_path):
    path = tmp_path / "no_markers.fcs"
    with open(path, "wb") as fh:
        flowio.create_fcs(fh, [1.0, 2.0], ["FL1-A", "FL2-A"])
    assert read_fcs(path).var_names.tolist() == ["FL1-A", "FL2-A"]


# --------------
# read_fcs_batch
# --------------


def test_read_fcs_batch_directory(fcs_dir):
    adata = read_fcs_batch(str(fcs_dir))
    assert adata.n_obs == 50
    assert adata.obs_names.is_unique
    assert list(adata.var_names) == ["FSC-A", "SSC-A", "CD3"]
    assert adata.var["channel"].tolist() == CHANNELS
    # files are read in name order, s1 (20 cells) before s2 (30 cells)
    assert adata.obs["batch"].value_counts().to_dict() == {"1": 30, "0": 20}
    assert "sample" not in adata.obs
    # Path objects work as well
    assert read_fcs_batch(fcs_dir).n_obs == 50


def test_read_fcs_batch_sample_ids(fcs_dir):
    adata = read_fcs_batch(str(fcs_dir), sample_ids=["stim", "ctrl"])
    assert adata.obs["sample"].value_counts().to_dict() == {"ctrl": 30, "stim": 20}
    adata = read_fcs_batch(str(fcs_dir), sample_id_from_filename=True)
    assert adata.obs["sample"].value_counts().to_dict() == {"s2": 30, "s1": 20}
    files = [str(fcs_dir / "s2_ctrl.fcs"), str(fcs_dir / "notes.txt")]
    assert read_fcs_batch(files, sample_ids=["ctrl"]).obs["sample"].unique().tolist() == ["ctrl"]
    with pytest.raises(ValueError, match="2 FCS files"):
        read_fcs_batch(str(fcs_dir), sample_ids=["only_one"])


def test_read_fcs_batch_no_reindex(fcs_dir):
    adata = read_fcs_batch(fcs_dir, reindex=False)
    assert list(adata.var_names) == CHANNELS


def test_read_fcs_batch_invalid_input(fcs_dir, tmp_path_factory):
    with pytest.raises(ValueError, match="directory path"):
        read_fcs_batch(str(fcs_dir / "s2_ctrl.fcs"))
    with pytest.raises(ValueError, match="No FCS files"):
        read_fcs_batch(tmp_path_factory.mktemp("empty"))
    with pytest.raises(ValueError, match="No FCS files"):
        read_fcs_batch([fcs_dir / "notes.txt"])


def test_read_and_merge_deprecated(fcs_dir):
    with pytest.warns(FutureWarning, match="read_fcs_batch"):
        adata = read_and_merge(str(fcs_dir), sample_id_from_filename=True)
    assert adata.obs["sample"].value_counts().to_dict() == {"s2": 30, "s1": 20}


# ---------
# write_fcs
# ---------


def test_write_fcs_roundtrip(oetjen18_t1, tmp_path):
    adata = read_fcs(oetjen18_t1)
    adata.obs["group"] = pd.Categorical(np.where(np.arange(adata.n_obs) % 2 == 0, "a", "b"))
    adata.var["selected"] = np.arange(adata.n_vars) % 2 == 0
    path = tmp_path / "out.fcs"
    write_fcs(path, adata)

    # channel names (not markers) are written as $PnN, so the spillover matrix still refers to existing channels
    fdata = flowio.FlowData(str(path))
    assert list(fdata.pnn_labels[:8]) == adata.var["channel"].iloc[:8].tolist()
    assert fdata.pns_labels[6] == "CD95"

    result = read_fcs(path)
    np.testing.assert_array_equal(result.X, adata.X)
    pd.testing.assert_index_equal(result.obs_names, adata.obs_names)
    pd.testing.assert_index_equal(result.var_names, adata.var_names)
    pd.testing.assert_series_equal(result.var["channel"], adata.var["channel"])
    pd.testing.assert_series_equal(result.var["$PnS"], adata.var["$PnS"])
    assert result.obs["group"].tolist() == adata.obs["group"].tolist()
    assert result.var["selected"].tolist() == adata.var["selected"].tolist()
    pd.testing.assert_frame_equal(_get_spillover(result), _get_spillover(adata))


def test_write_fcs_does_not_modify_adata(oetjen18_t1, tmp_path):
    adata = read_fcs(oetjen18_t1)[:100].copy()
    var_before = adata.var.copy()
    write_fcs(tmp_path / "out.fcs", adata)
    pd.testing.assert_frame_equal(adata.var, var_before)


def test_write_fcs_without_channel_column(tmp_path):
    adata = anndata.AnnData(
        np.arange(12, dtype=np.float32).reshape(4, 3), var=pd.DataFrame(index=["FSC-A", "SSC-A", "CD3"])
    )
    path = tmp_path / "out.fcs"
    write_fcs(path, adata, index_channel=None)
    assert list(flowio.FlowData(str(path)).pnn_labels) == ["FSC-A", "SSC-A", "CD3"]
    result = read_fcs(path)
    np.testing.assert_array_equal(result.X, adata.X)
    assert result.var_names.tolist() == ["FSC-A", "SSC-A", "CD3"]


def test_write_fcs_warns_about_dropped_slots(fcs_dir, tmp_path):
    adata = read_fcs(fcs_dir / "s2_ctrl.fcs")
    adata.layers["original"] = adata.X.copy()
    with pytest.warns(FCSConversionWarning, match="layers"):
        write_fcs(tmp_path / "out.fcs", adata)


def test_write_fcs_compensated_data(oetjen18_t1, tmp_path):
    from pytometry.pp import compensate

    adata = read_fcs(oetjen18_t1)
    compensate(adata)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FCSConversionWarning)  # layers["original"] is dropped
        write_fcs(tmp_path / "out.fcs", adata)
    np.testing.assert_allclose(read_fcs(tmp_path / "out.fcs").X, adata.X)


# ---------------
# write_fcs_batch
# ---------------


def test_write_fcs_batch_roundtrip(fcs_dir, tmp_path):
    adata = read_fcs_batch(fcs_dir, sample_id_from_filename=True)
    out = tmp_path / "out"
    paths = write_fcs_batch(out, adata)
    assert [path.name for path in paths] == ["0.fcs", "1.fcs"]
    assert sorted(path.name for path in out.iterdir()) == ["0.fcs", "1.fcs"]

    result = read_fcs_batch(out)
    np.testing.assert_array_equal(result.X, adata.X)
    assert result.var_names.tolist() == adata.var_names.tolist()
    assert result.obs["batch"].tolist() == adata.obs["batch"].tolist()
    # obs is stored in the files
    assert result.obs["sample"].tolist() == adata.obs["sample"].tolist()


def test_write_fcs_batch_filenames(fcs_dir, tmp_path):
    adata = read_fcs_batch(fcs_dir, sample_id_from_filename=True)
    out = tmp_path / "out"
    paths = write_fcs_batch(out, adata, batch_key="sample", filenames={"s1": "stim.fcs", "s2": "ctrl.fcs"})
    assert [path.name for path in paths] == ["stim.fcs", "ctrl.fcs"]
    assert read_fcs(out / "ctrl.fcs").n_obs == 30
    assert read_fcs(out / "stim.fcs").n_obs == 20


def test_write_fcs_batch_invalid(fcs_dir, tmp_path):
    adata = read_fcs_batch(fcs_dir)
    tmp_path = tmp_path / "out"
    with pytest.raises(KeyError, match="'missing' is not a column"):
        write_fcs_batch(tmp_path, adata, batch_key="missing")
    with pytest.raises(KeyError, match="No file name given for batch '1'"):
        write_fcs_batch(tmp_path, adata, filenames={"0": "a.fcs"})
    with pytest.raises(ValueError, match="must not contain directories"):
        write_fcs_batch(tmp_path, adata, filenames={"0": "a.fcs", "1": "../b.fcs"})
    with pytest.raises(ValueError, match="share file names: a.fcs"):
        write_fcs_batch(tmp_path, adata, filenames={"0": "a.fcs", "1": "a.fcs"})
    adata.obs["with_missing"] = pd.Series(["x"] * (adata.n_obs - 1) + [None], index=adata.obs_names)
    with pytest.raises(ValueError, match="missing values"):
        write_fcs_batch(tmp_path, adata, batch_key="with_missing")
    # nothing is written if the arguments are invalid
    assert not tmp_path.exists()
