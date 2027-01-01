"""The numbers and citations in paper/ must agree with the recorded results."""
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("paper_scores", ROOT / "benchmark" / "scores.py")
scores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scores)
RUNS = [json.loads(line) for line in (ROOT / "benchmark/release/eth3d.jsonl").open()]
MACROS = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([\d.]+)\}", (ROOT / "paper/numbers.tex").read_text()))


@pytest.mark.parametrize("macro, setting, column", [("ethA", "default", 0), ("ethB", "16384", 1),
                                                    ("ethEmb", "embedded", 0), ("ethAll", "everything", 1)])
def test_eth3d_macro_matches_per_pair_errors(macro, setting, column):
    # column 0 is the 0.5 px threshold (8192 keypoints), column 1 is 1 px (16384)
    errors = np.array([r["errors"] for r in RUNS if r["setting"] == setting])[:, :, column]
    assert len(errors) == 1462
    assert f"{np.mean([scores.auc(errors[:, order]) for order in range(3)]):.1f}" == MACROS[macro]


def test_every_citation_has_an_entry_and_every_entry_is_cited():
    cited = {k.strip() for group in re.findall(r"\\citet?p?\{([^}]*)\}", (ROOT / "paper/dash.tex").read_text())
             for k in group.split(",")}
    entries = set(re.findall(r"@\w+\{([^,\s]+),", (ROOT / "paper/refs.bib").read_text()))
    assert cited == entries
