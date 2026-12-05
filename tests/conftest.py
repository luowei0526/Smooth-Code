from pathlib import Path

import pytest

from smooth_code.config import AuthSettings

FAKE_KEY = "fixture-only-smooth-code-token"


@pytest.fixture
def auth() -> AuthSettings:
    return AuthSettings(
        provider="deepseek", base_url="https://api.deepseek.com", api_key=FAKE_KEY, model="deepseek-flash"
    )


def pytest_addoption(parser):
    parser.addoption("--live-deepseek", action="store_true", help="Run real DeepSeek API smoke tests.")
    parser.addoption("--live-mcp", action="store_true", help="Run the actual MCP presets and read-only probes.")


@pytest.fixture(scope="session")
def live_root(pytestconfig) -> Path:
    if not pytestconfig.getoption("--live-deepseek"):
        pytest.skip("Use --live-deepseek to send live API requests.")
    return pytestconfig.rootpath
