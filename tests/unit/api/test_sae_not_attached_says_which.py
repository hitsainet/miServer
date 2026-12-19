# ruff: noqa: F811 - pytest fixtures imported from the S-1 late-bind file are redefined as arguments
"""`SAE_NOT_ATTACHED` says which SAE is needed and which are attached, not "none is attached" (train S-4).

The live check 3.3 (2026-11-29) activated a cluster bound to SAE X with SAE Y attached. The refusal's code and
`details` were right (`profile_sae_id` X, `attached` Y), but its `message` and `details.user_message` said "No SAE is
currently attached to the model. Please attach an SAE first.": the management handler replaced the raise site's
sentence with the code's generic one from `ERROR_MESSAGES`, which was false while another SAE was attached. The
code has no generic sentence now (as INSUFFICIENT_MEMORY and VALIDATION_ERROR have none), so the raise site's
sentence is the message, and the targeting rule names a cluster as a cluster.

Through the LIVE app (`create_app` and its handlers), on both activation routes. Controls: record
`0xcc/reviews/train_s4_2026-11-29.md`.
"""

from __future__ import annotations

import pytest

from miserver.services.sae_service import AttachedSAEState
from tests.unit.api.test_sae_id_length_agrees_with_columns import SAE_X, SAE_Y, app, client  # noqa: F401
from tests.unit.services.test_cluster_late_bind_weights import (  # noqa: F401 - fixtures
    H_A,
    _attach,
    _definition,
    _registry,
    sae_service,
    service,
)

FALSE_SENTENCE = "No SAE is currently attached"


async def _cluster_bound_to_x_with_y_attached(service) -> str:
    definition = _definition(H_A)
    _attach(definition, H_A, sae_id=SAE_X)
    item = await service.import_definition(definition)
    assert item.status == "imported", item
    AttachedSAEState().clear(layer=int(definition.sae.layer))
    _attach(definition, H_A, sae_id=SAE_Y)
    return item.profile_id


@pytest.mark.parametrize("route", ["/api/clusters/{id}/activate", "/api/profiles/{id}/activate"])
async def test_a_cluster_bound_to_x_with_y_attached_names_both(client, service, sae_service, route):
    profile_id = await _cluster_bound_to_x_with_y_attached(service)
    body = {} if "profiles" in route else None
    response = await client.post(route.format(id=profile_id), json=body)
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["code"] == "SAE_NOT_ATTACHED"
    message = error["message"]
    assert FALSE_SENTENCE not in message and FALSE_SENTENCE not in error["details"]["user_message"], error
    assert message.startswith("Cluster '") and f"SAE '{SAE_X}' at layer 12, which is not attached" in message
    assert f"Attached: ({SAE_Y}, layer 12)" in message, message
    assert error["details"]["user_message"] == message == error["details"]["technical_message"]
    # The technical details are as they were.
    assert error["details"]["profile_sae_id"] == SAE_X and error["details"]["profile_layer"] == 12
    assert error["details"]["attached"] == [{"sae_id": SAE_Y, "layer": 12}]
    sae_service.steer_entry.assert_not_called()


async def test_with_x_attached_the_same_cluster_activates(client, service, sae_service):
    """The control: the refusal above is the SAE's absence, not the fixture."""
    definition = _definition(H_A)
    _attach(definition, H_A, sae_id=SAE_X)
    item = await service.import_definition(definition)
    response = await client.post(f"/api/clusters/{item.profile_id}/activate")
    assert response.status_code == 200, response.text
    assert sae_service.steer_entry.call_count == 1


async def test_a_plain_profile_is_named_a_profile(client, sae_service):
    _attach(_definition(H_A), H_A, sae_id=SAE_Y)
    created = await client.post("/api/profiles", json={"name": "plain", "sae_id": SAE_X, "layer": 12,
                                                       "steering": {"3": 1.0}})
    response = await client.post(f"/api/profiles/{created.json()['data']['id']}/activate", json={})
    assert response.status_code == 400, response.text
    message = response.json()["error"]["message"]
    assert message.startswith("Profile 'plain' steers") and SAE_X in message and SAE_Y in message, message


async def test_with_nothing_attached_the_sentence_says_so():
    """A call that needs any SAE, with none attached, still says none is attached: the raise site's own sentence."""
    import json
    from types import SimpleNamespace

    from miserver.api.exception_handlers import miserver_error_handler
    from miserver.core.errors import SAENotAttachedError
    from miserver.services.sae_service import NO_SAE_ATTACHED, SAEService

    service_ = SAEService.__new__(SAEService)  # the real method; nothing attached (the autouse registry reset)
    service_._sae_state = AttachedSAEState()
    with pytest.raises(SAENotAttachedError) as raised:
        service_.set_steering(3, 1.0)
    request = SimpleNamespace(url=SimpleNamespace(path="/api/saes/steering"), method="POST")
    body = json.loads((await miserver_error_handler(request, raised.value)).body)
    assert body["error"]["code"] == "SAE_NOT_ATTACHED"
    assert body["error"]["message"] == NO_SAE_ATTACHED == body["error"]["details"]["user_message"]
