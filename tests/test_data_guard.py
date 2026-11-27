import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root

import pytest

from cap.utils import check_data_config, save_json
from configs.study1 import PRESETS, REGIME_CANDIDATES


def test_check_data_config_accepts_matching_settings(tmp_path):
    check_data_config(str(tmp_path), {"n_benign": 1})  # no data_summary.json yet: nothing to check
    save_json({"config": {"n_benign": 120000, "seed": 3, "ratios": [1, 4]}, "generator_version": "v1"},
              str(tmp_path / "data_summary.json"))
    check_data_config(str(tmp_path), {"n_benign": 120000, "seed": 3, "ratios": (1, 4), "new_field": 5}, "v1")


def test_check_data_config_rejects_other_settings(tmp_path):
    save_json({"config": {"n_benign": 120000}, "generator_version": "v1"}, str(tmp_path / "data_summary.json"))
    with pytest.raises(RuntimeError):
        check_data_config(str(tmp_path), {"n_benign": 240000})
    with pytest.raises(RuntimeError):
        check_data_config(str(tmp_path), {"n_benign": 120000}, "v2")


def test_regime_candidates_match_presets():
    for name, (tokens, benign) in REGIME_CANDIDATES.items():
        assert PRESETS[name]["data"]["total_tokens"] == tokens, name
        assert PRESETS[name]["data"]["n_benign"] == benign, name
