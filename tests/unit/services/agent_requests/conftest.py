import pytest


@pytest.fixture(autouse=True)
def _no_counts_left():
    """The agent counters are the process's own."""
    from miserver.services.agent_requests.stats import STATS

    STATS.clear()
    yield
    STATS.clear()
