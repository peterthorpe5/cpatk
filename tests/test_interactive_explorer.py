"""Check numerical integrity, escaping and graceful degradation of the portable map."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from cpatk.explorer import profile_explorer
from cpatk.reporting import make_html_report

DATA = pd.DataFrame(
    np.random.default_rng(3).normal(size=(40, 5)), columns=[f"latent_{i}" for i in range(5)]
)
DATA["guide"] = ["</script><img onerror=oops>"] + ["A"] * 39


def test_clusters_use_full_space_and_selection_is_deterministic(tmp_path):
    """Keep distinct row IDs, omit incomplete inputs and encode hostile metadata safely.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    frame = DATA.copy()
    frame.loc[3, "latent_1"] = np.inf
    page = profile_explorer(table=frame)
    assert "1 incomplete" in page and "<img onerror" not in page
    rows = json.loads(re.search(r"data-profiles>(.*?)</script>", page)[1])
    assert len(rows["points"]) == 39 and 4 not in {r[0] for r in rows["points"]}
    assert rows["points"][0][-1] == frame.guide.iloc[0]
    assert len({r[3] for r in rows["points"]}) == 6
    first = profile_explorer(table=frame, limit=20)
    assert "uniform sample" in first and first == profile_explorer(table=frame, limit=20)
    path = make_html_report(
        title="Screen",
        output_path=tmp_path / "out.html",
        summary_tables={"contrastive_learning_latent": frame},
    )
    content = path.read_text()
    assert 'href="#profile-map"' in content and content.count("data-profiles>") == 1
    assert "Download TSV" in content and "Latent space" in content


def test_well_map_and_unusable_profiles():
    """Return no graph for degenerate input and distinguish measured wells from latent values.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert not profile_explorer(table=DATA.iloc[:2])
    assert not profile_explorer(table=pd.DataFrame(np.ones((6, 2))), features=[0, 1])
    assert not profile_explorer(table=DATA[["guide"]])
    wide = pd.DataFrame(np.eye(72))
    text = profile_explorer(table=wide, features=list(wide.columns))
    assert "Well profile space" in text and "72 dimensions" in text
    for options in [
        {"limit": 2},
        {"clusters": 1},
        {"features": ["absent"]},
        {"features": ["guide", "guide"]},
    ]:
        with pytest.raises(ValueError):
            profile_explorer(table=DATA, **options)
