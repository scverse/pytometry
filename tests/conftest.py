from pathlib import Path
from urllib.request import urlretrieve

import pytest

# FCS file with T cell panel from Oetjen et al. 2018 (https://insight.jci.org/articles/view/124928), with a spillover
# matrix. Original file name: 2-13-17 T cell Panel_T_E_G05_004.fcs, from http://flowrepository.org/id/FR-FCM-ZYQ9
OETJEN18_T1_URL = "https://lamindb-dev-datasets.s3.amazonaws.com/.lamindb/DBNEczSgBui0bbzBXMGH.fcs"


@pytest.fixture(scope="session")
def oetjen18_t1(tmp_path_factory) -> Path:
    """Path of the example dataset, downloaded once per test process into a directory of its own.

    Each pytest-xdist worker downloads its own copy, so workers do not overwrite each other's copy while reading it.
    """
    path = tmp_path_factory.mktemp("data") / "oetjen18_t1.fcs"
    urlretrieve(OETJEN18_T1_URL, path)
    return path
