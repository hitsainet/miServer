"""A private repo the token cannot read answers like a missing one: the refusal must name the token (2026-12-30)."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import httpx
import pytest
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

from miserver.core.errors import ValidationError
from miserver.services import cluster_hub_service as hub
from miserver.services.probe_hub_service import ProbeHubService


def _error(kind):
    response = httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/x/y"))
    return kind("404", response=response) if kind is RepositoryNotFoundError else kind("404")


@pytest.mark.parametrize(("kind", "names_token"), [(RepositoryNotFoundError, True), (EntryNotFoundError, False)])
def test_a_hidden_repo_names_the_token_and_a_missing_file_does_not(kind, names_token):
    service = ProbeHubService()
    with patch.object(hub, "_download_file_sync", side_effect=_error(kind)):
        with pytest.raises(ValidationError) as refused:
            asyncio.run(service.fetch_definition("owner/private", "p.probe.json"))
    assert "Definition not found on the Hub: owner/private/p.probe.json" in str(refused.value.message)
    assert ("token cannot read it" in str(refused.value.message)) is names_token


def test_browsing_a_hidden_repo_names_the_token():
    service = ProbeHubService()
    with patch.object(hub, "_list_repo_files_sync", side_effect=_error(RepositoryNotFoundError)):
        with pytest.raises(ValidationError, match="token cannot read it"):
            asyncio.run(service.list_definitions("owner/private"))
