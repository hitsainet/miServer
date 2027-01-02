"""No test reaches a live app by its cluster or LAN name (`tests/conftest.py: no_live_cluster`, 2026-12-30)."""

import socket

import httpx
import pytest

NAMES = [
    "miserver-backend.miserver.svc",
    "miserver-backend.miserver.svc.cluster.local",
    "miserver-backend.miserver.svc.cluster.local.",
    "k8s-miserver.hitsai.local",
]


@pytest.mark.parametrize("name", NAMES)
def test_a_cluster_name_never_resolves(name):
    with pytest.raises(socket.gaierror, match="tests do not reach the cluster"):
        socket.getaddrinfo(name, 8000)


def test_the_http_client_the_app_uses_is_covered():
    with pytest.raises(httpx.ConnectError, match="tests do not reach the cluster"):
        httpx.get("http://miserver-backend.miserver.svc:8000/v1/models")


async def test_the_async_client_is_covered():
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.ConnectError, match="tests do not reach the cluster"):
            await client.get("http://miserver-backend.miserver.svc:8000/v1/models")


def test_other_names_still_resolve():
    assert socket.getaddrinfo("localhost", 80)
