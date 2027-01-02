"""Which model an agent's request means (057 FR-057.22 to FR-057.25). Mutations M-1 and M-2."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import miserver.services.agent_requests as package
from miserver.services.agent_requests import resolve_agent_model
from miserver.services.agent_requests.errors import AgentModelUnknownError, AgentNoModelError

INFO = SimpleNamespace(name="org/base", served_name="org/base@run-3", base_served_name="org/base", model_id=1)


def inference(info=INFO):
    loads = AsyncMock()
    return SimpleNamespace(get_loaded_model_info=lambda: info, load_model_and_wait=loads,
                           model_service=MagicMock(load_model_and_wait=loads), loads=loads)


@pytest.mark.parametrize("name", ["org/base@run-3", "org/base", "claude-sonnet"])
def test_a_resident_or_mapped_name_answers_as_the_loaded_model(name):
    """M-2. The served name comes back, never the mapped one (FR-057.24)."""
    inf = inference()
    assert resolve_agent_model(name, inf, ["claude-sonnet"]) == "org/base@run-3"
    assert inf.loads.call_count == 0


@pytest.mark.parametrize("mapped", [[], ["other"]])
def test_another_name_is_refused_and_names_the_loaded_model(mapped):
    """M-1."""
    inf = inference()
    with pytest.raises(AgentModelUnknownError) as exc:
        resolve_agent_model("claude-sonnet", inf, mapped)
    assert exc.value.status_code == 404
    assert "org/base@run-3" in exc.value.message and "claude-sonnet" in exc.value.message
    assert inf.loads.call_count == 0


@pytest.mark.parametrize("name", ["org/base", "claude-sonnet"])
def test_with_nothing_loaded_the_client_is_told_not_to_retry(name):
    inf = inference(info=None)
    with pytest.raises(AgentNoModelError) as exc:
        resolve_agent_model(name, inf, ["claude-sonnet"])
    assert exc.value.status_code == 503 and exc.value.headers == {"x-should-retry": "false"}
    assert exc.value.next_tool == "miserver_load_model" and exc.value.message_is_client_safe
    assert inf.loads.call_count == 0


def test_no_module_of_the_package_can_reach_a_load():
    """Read from the syntax tree, so a comment or a docstring cannot decide it."""
    modules = sorted(Path(package.__file__).parent.glob("*.py"))
    assert len(modules) >= 5
    banned = {"load_model_and_wait", "load_model", "unload_model", "ModelService", "get_model_service"}
    for path in modules:
        tree = ast.parse(path.read_text())
        named = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        named |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        named |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert not named & banned, f"{path.name}: {named & banned}"
