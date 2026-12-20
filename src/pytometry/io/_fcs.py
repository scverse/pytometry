import os
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anndata
import anndata_fcs
import numpy as np
import pandas as pd
from anndata import AnnData
from anndata.utils import make_index_unique
from tqdm.auto import tqdm

CHANNEL_KEY = "channel"
"""var column holding the channel names (``$PnN``) of the FCS file."""

MARKER_KEY = "$PnS"
"""var column holding the marker names (``$PnS``), as created by anndata-fcs."""


def read_fcs(
    path: str | os.PathLike[str],
    reindex: bool = True,
    ignore_offset_error: bool = False,
    ignore_offset_discrepancy: bool = False,
    use_header_offsets: bool = False,
) -> AnnData:
    """Read FCS file and convert into AnnData format.

    The file is read with :func:`anndata_fcs.read_fcs`, which keeps all metadata of the FCS file:

    * ``X`` holds the event data as stored in the file.
    * ``var["channel"]`` holds the channel names (``$PnN``).
    * Per-channel keywords are stored in ``var`` columns named after the keyword, e.g. ``var["$PnS"]`` holds the
      marker names and ``var["$PnR"]`` the channel ranges.
    * Global keywords (e.g. the spillover matrix) are stored in ``uns["fcs"]["text"]``.

    Parameters
    ----------
    path
        location of fcs file to parse
    reindex
        use the marker names (``$PnS``) as variable names, and the channel names (``$PnN``) for channels without a
        marker. If False, the channel names are used as variable names.
    ignore_offset_error
        Ignore data offset error. Default is False
    ignore_offset_discrepancy
        Ignore discrepancy between the HEADER and TEXT values for the DATA byte offset location.
        Default is False
    use_header_offsets
        Use the HEADER section for the data offset locations. Default is False.
        Setting this option to True also suppresses an error in cases of an offset discrepancy.

    Returns
    -------
    An AnnData object of the fcs file
    """
    adata = anndata_fcs.read_fcs(
        path,
        ignore_offset_error=ignore_offset_error,
        ignore_offset_discrepancy=ignore_offset_discrepancy,
        use_header_offsets=use_header_offsets,
    )

    # Files written by `write_fcs` do not store this column, but other files may (e.g. written by anndata-fcs)
    if CHANNEL_KEY in adata.var.columns:
        adata.var = adata.var.drop(columns=CHANNEL_KEY)
    channels = [str(name) for name in adata.var_names]
    adata.var.insert(0, CHANNEL_KEY, channels)

    if reindex and MARKER_KEY in adata.var.columns:
        markers = adata.var[MARKER_KEY].str.strip()
        has_marker = (markers.notna() & (markers != "")).to_numpy()
        names = np.where(has_marker, markers.to_numpy(dtype=object, na_value=""), channels)
        adata.var_names = make_index_unique(pd.Index([str(name) for name in names]))
    return adata


def read_fcs_batch(
    files: str | os.PathLike[str] | list[str | os.PathLike[str]],
    sample_ids: list[Any] | None = None,
    sample_id_from_filename: bool = False,
    sample_id_index: int = 0,
    sample_id_sep: str = "_",
    reindex: bool = True,
    ignore_offset_error: bool = False,
    ignore_offset_discrepancy: bool = False,
    use_header_offsets: bool = False,
) -> AnnData:
    """Read and merge multiple FCS files into a single AnnData object.

    Parameters
    ----------
    files
        either a list of file paths or a directory path. Files without the `.fcs` extension are ignored.
    sample_ids
        sample id of each FCS file, in the order of `files` (sorted by name for a directory), added as
        `adata.obs["sample"]`
    sample_id_from_filename
        whether to take the sample ids from the file names, if `sample_ids` is None
    sample_id_index
        which part of the file name (without its extension) to use as the sample id
    sample_id_sep
        separator to use when splitting the file name
    reindex
        use the marker names as variable names, see :func:`~pytometry.io.read_fcs`
    ignore_offset_error
        Ignore data offset error. Default is False
    ignore_offset_discrepancy
        Ignore discrepancy between the HEADER and TEXT values for the DATA byte offset location.
        Default is False
    use_header_offsets
        Use the HEADER section for the data offset locations. Default is False.
        Setting this option to True also suppresses an error in cases of an offset discrepancy.

    Returns
    -------
    Merged AnnData object, with the index of each cell's file in `adata.obs["batch"]`. Only metadata shared by all
    files is kept in `adata.var` and `adata.uns["fcs"]`.
    """
    if isinstance(files, str | os.PathLike):
        if not Path(files).is_dir():
            raise ValueError("files must be a list of files or a directory path")
        paths = sorted(f for f in Path(files).iterdir() if f.suffix.lower() == ".fcs")
    elif isinstance(files, list):
        paths = [Path(f) for f in files if Path(f).suffix.lower() == ".fcs"]
    else:
        raise TypeError(f"files must be a list of files or a directory path, got {type(files).__name__}")
    if len(paths) == 0:
        raise ValueError("No FCS files found")

    if sample_ids is None and sample_id_from_filename:
        sample_ids = [path.stem.split(sample_id_sep)[sample_id_index] for path in paths]
    elif sample_ids is not None and len(sample_ids) != len(paths):
        raise ValueError(f"Got {len(sample_ids)} sample_ids for {len(paths)} FCS files")

    adata_stack = []
    for i, path in enumerate(tqdm(paths, desc="Loading FCS files")):
        adata = read_fcs(
            path,
            reindex=reindex,
            ignore_offset_error=ignore_offset_error,
            ignore_offset_discrepancy=ignore_offset_discrepancy,
            use_header_offsets=use_header_offsets,
        )
        if sample_ids is not None:
            adata.obs["sample"] = sample_ids[i]
        adata_stack.append(adata)
    return anndata.concat(
        adata_stack,
        join="outer",
        merge="same",
        uns_merge="unique",
        label="batch",
        keys=[str(i) for i in range(len(adata_stack))],
        index_unique="-",
    )


def read_and_merge(*args: Any, **kwargs: Any) -> AnnData:
    """Read and merge multiple FCS files into a single AnnData object.

    .. deprecated:: 0.2.0
        Use :func:`~pytometry.io.read_fcs_batch` instead, which takes the same arguments.
    """
    warnings.warn("read_and_merge is deprecated, use pytometry.io.read_fcs_batch instead.", FutureWarning, stacklevel=2)
    return read_fcs_batch(*args, **kwargs)


def write_fcs(path: str | os.PathLike[str], adata: AnnData, **kwargs: Any) -> None:
    """Write an AnnData object to an FCS file.

    The file is written with :func:`anndata_fcs.write_fcs`. ``X`` is written as event data, with the channel names in
    ``var["channel"]`` (or ``var_names`` if there is no such column) as ``$PnN``. Per-channel keywords in the ``$Pn...``
    columns of ``var`` (e.g. the marker names in ``var["$PnS"]``) and global keywords in ``uns["fcs"]["text"]`` are
    written as FCS keywords. ``obs``, ``obs_names`` and other ``var`` columns are stored in the file as well and
    restored by :func:`~pytometry.io.read_fcs`.

    If ``var["channel"]`` exists, ``var_names`` are not stored: :func:`~pytometry.io.read_fcs` derives them from the
    marker names again. To rename markers in the written file, change ``var["$PnS"]``.

    Information that cannot be stored in FCS files (e.g. ``layers``, ``obsm`` or ``uns`` entries other than
    ``uns["fcs"]``) is dropped with a :class:`anndata_fcs.FCSConversionWarning`.

    Parameters
    ----------
    path
        location of the fcs file to write
    adata
        AnnData object to write. It is not modified.
    **kwargs
        Passed to :func:`anndata_fcs.write_fcs`, e.g. ``index_channel=None`` to omit the event index channel or
        ``store_obs=False`` to not store ``obs``.
    """
    anndata_fcs.write_fcs(path, _with_channel_names(adata), **kwargs)


def write_fcs_batch(
    directory: str | os.PathLike[str],
    adata: AnnData,
    batch_key: str = "batch",
    *,
    filenames: Mapping[Any, str] | None = None,
    **kwargs: Any,
) -> list[Path]:
    """Write an AnnData object to one FCS file per batch.

    This is the counterpart of :func:`~pytometry.io.read_fcs_batch`. Each file holds the cells of one batch and is
    written with :func:`~pytometry.io.write_fcs`.

    Parameters
    ----------
    directory
        directory to write the fcs files to. It is created if it does not exist. Existing files are overwritten.
    adata
        AnnData object to write. It is not modified.
    batch_key
        column of `adata.obs` holding the batch of each cell
    filenames
        file name for each batch. Defaults to `"{batch}.fcs"`.
    **kwargs
        Passed to :func:`anndata_fcs.write_fcs`, see :func:`~pytometry.io.write_fcs`.

    Returns
    -------
    Paths of the written fcs files, in order of the first appearance of each batch in `adata.obs[batch_key]`.
    """
    if batch_key not in adata.obs.columns:
        raise KeyError(f"'{batch_key}' is not a column of adata.obs")
    batches = adata.obs[batch_key]
    if batches.isna().any():
        raise ValueError(f"adata.obs['{batch_key}'] contains missing values")

    # Validate all file names before writing the first file
    batch_files: dict[Any, str] = {}
    for batch in batches.drop_duplicates().tolist():
        if filenames is None:
            filename = f"{batch}.fcs"
        elif batch in filenames:
            filename = filenames[batch]
        else:
            raise KeyError(f"No file name given for batch '{batch}'")
        if filename in ("", ".", "..") or Path(filename).name != filename:
            raise ValueError(f"Invalid file name '{filename}' for batch '{batch}': must not contain directories")
        batch_files[batch] = filename
    duplicates = pd.Index(batch_files.values())
    if not duplicates.is_unique:
        raise ValueError(f"Batches share file names: {', '.join(duplicates[duplicates.duplicated()].unique())}")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for batch, filename in tqdm(batch_files.items(), desc="Writing FCS files"):
        path = directory / filename
        write_fcs(path, adata[(batches == batch).to_numpy()], **kwargs)
        paths.append(path)
    return paths


def _with_channel_names(adata: AnnData) -> AnnData:
    """AnnData object sharing the data of `adata`, with the channel names as `var_names` for writing.

    `read_fcs` (with `reindex=True`) uses marker names as `var_names` and stores the channel names in
    `var["channel"]`. They are restored, so that they are written as `$PnN`, and `$PnN` matches the channel names of
    the spillover matrix. The `var_names` are kept in a column, which is restored by `read_fcs`.
    """
    var = adata.var
    if CHANNEL_KEY not in var.columns:
        return adata
    channels = var[CHANNEL_KEY]
    names = np.where(channels.isna().to_numpy(), adata.var_names, channels.to_numpy(dtype=object))
    var = var.drop(columns=CHANNEL_KEY)
    var.index = pd.Index([str(name) for name in names])

    # Keep all other slots, so that anndata-fcs warns about information that cannot be stored
    return AnnData(
        X=adata.X,
        obs=adata.obs,
        var=var,
        uns=adata.uns,
        layers={key: value for key, value in adata.layers.items() if key is not None},
        obsm=dict(adata.obsm),
        varm=dict(adata.varm),
        obsp=dict(adata.obsp),
        varp=dict(adata.varp),
        raw=adata.raw,
    )
