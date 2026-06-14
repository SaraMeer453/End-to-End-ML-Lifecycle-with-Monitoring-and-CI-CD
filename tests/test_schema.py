# tests/test_schema.py
# Unit test for schema change detection logic.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.ingestion import detect_schema_changes  # noqa: E402


def test_feature_added():
    """If a new feature appears in the new schema, it should be detected as 'added'."""
    old_schema = ["feature_0", "feature_1"]
    new_schema = ["feature_0", "feature_1", "feature_2"]

    added, removed = detect_schema_changes(old_schema, new_schema)

    assert "feature_2" in added
    assert removed == []


def test_feature_removed():
    """If a feature disappears from the new schema, it should be detected as 'removed'."""
    old_schema = ["feature_0", "feature_1", "feature_2"]
    new_schema = ["feature_0", "feature_1"]

    added, removed = detect_schema_changes(old_schema, new_schema)

    assert "feature_2" in removed
    assert added == []


def test_no_schema_change():
    """If schema is unchanged, both added and removed should be empty."""
    old_schema = ["feature_0", "feature_1"]
    new_schema = ["feature_0", "feature_1"]

    added, removed = detect_schema_changes(old_schema, new_schema)

    assert added == []
    assert removed == []


def test_feature_added_and_removed_simultaneously():
    """If one feature is added and another removed at the same time, both should be detected."""
    old_schema = ["feature_0", "feature_1"]
    new_schema = ["feature_0", "feature_2"]

    added, removed = detect_schema_changes(old_schema, new_schema)

    assert "feature_2" in added
    assert "feature_1" in removed
