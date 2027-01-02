"""The model catalog file that the Codex manual page gives to copy (059 task 4.1, FR-059.16).

That Codex 0.180.0 starts with this file is shown by the `codex-0.180.0_catalog` recording, which was made with it.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "manual" / "static" / "codex-model-catalog.json"
PAGE = ROOT / "manual" / "docs" / "tutorials" / "codex.md"
NAME = "REPLACE-WITH-LOADED-MODEL-NAME"


def entry() -> dict:
    catalog = json.loads(FILE.read_text())
    assert list(catalog) == ["models"] and len(catalog["models"]) == 1
    return catalog["models"][0]


def test_the_entry_has_exactly_the_fields_that_were_tried_with_codex():
    """A field more or less changes what Codex does. `apply_patch_tool_type` would offer a free-form tool, which miServer
    leaves out, so the model would be told of a tool it never gets."""
    assert "apply_patch_tool_type" not in entry()
    assert set(entry()) == {
        "slug", "display_name", "base_instructions", "supported_reasoning_levels", "shell_type", "visibility",
        "supported_in_api", "priority", "support_verbosity", "truncation_policy", "experimental_supported_tools",
        "input_modalities", "context_window"}


def test_the_placeholders_cannot_be_taken_for_a_real_model():
    assert entry()["slug"] == NAME
    assert entry()["context_window"] == 0


def test_the_entry_declares_a_text_only_model():
    """Codex then sends a note in place of a picture. Without it a picture in a user message is refused for good."""
    assert entry()["input_modalities"] == ["text"]
    assert entry()["supported_reasoning_levels"] == entry()["experimental_supported_tools"] == []


def test_the_manual_page_gives_the_file_and_names_what_to_change():
    page = PAGE.read_text()
    assert f"/{FILE.name}" in page and f'.codex/{FILE.name}"' in page
    assert f"`{NAME}`" in page and "`context_window`" in page
