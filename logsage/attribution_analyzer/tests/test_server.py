import json
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from attribution_analyzer.attribution_classes import (
    AppLogs,
    AppLogsLen,
    AttributionID,
    AttributionRequest,
    ErrorAttribution,
    ErrorAttributionWithJobId,
    JobLogsResult,
    LogsRequest,
    NewAttributionRequest,
)
from attribution_analyzer.server import Config, app

# Create test client
client = TestClient(app)

# Mock data
MOCK_JOB_ID = "12345"
MOCK_CLUSTER = "cw-dfw"
MOCK_ATTRIBUTION_ID = "test-attribution-id"
MOCK_LOG_LINES = ["test log line 1", "test log line 2"]
MOCK_ERROR_ATTRIBUTION_FROM_JOB_ID = ErrorAttribution(
    application_errors=[],
    system_errors=[],
    attribution="Test attribution",
    application_errors_unique=[],
    system_errors_unique=[],
    training_stage="test stage",
    application_system_correlation="test correlation",
    isolated_nodes=[],
    isolated_gpu_ranks=[],
    job_id=MOCK_JOB_ID,
)
MOCK_ERROR_ATTRIBUTION_FROM_LOGS = ErrorAttribution(
    application_errors=[],
    system_errors=[],
    attribution="Test attribution",
    application_errors_unique=[],
    system_errors_unique=[],
    training_stage="test stage",
    application_system_correlation="test correlation",
    isolated_nodes=[],
    isolated_gpu_ranks=[],
    job_id="",
)


@pytest.fixture
def mock_config():
    """Fixture to provide test configuration."""
    with patch("attribution_analyzer.server.Config") as mock:
        mock.MAX_JOB_AGE_DAYS = 7
        mock.LOKI_AUTH_TOKEN = "test-token"
        mock.LOKI_URL = "http://test-loki"
        mock.FAST_API_ROOT_PATH = ""
        mock.DEBUG = True
        mock.NVIDIA_API_KEY = "test-key"
        mock.CLUSTER_NAME_ID_MAP = {
            "cw-dfw": "draco-cw-DFW",
            "cw-pdx": "draco-cw-PDX",
            "aws-iad": "draco-aws-IAD",
        }
        yield mock


@pytest.fixture
def mock_llm():
    """Fixture to provide mock LLM instance."""
    with patch("attribution_analyzer.server.ChatNVIDIA") as mock:
        yield mock


@pytest.fixture
def mock_loki_client():
    """Fixture to provide mock Loki client."""
    with patch("attribution_analyzer.server.LokiLogFetcher") as mock:
        mock_instance = Mock()
        mock_instance.fetch_logs.return_value = Mock(log_lines=MOCK_LOG_LINES)
        mock.return_value = mock_instance
        yield mock_instance


def test_healthcheck():
    """Test health check endpoint."""
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "OK"}


@patch("attribution_analyzer.server.loki_client.fetch_logs")
def test_logs_for_job(mock_fetch_logs):
    """Test logs for job endpoint."""
    mock_fetch_logs.return_value = Mock(log_lines=MOCK_LOG_LINES)
    response = client.get(f"/logs?cluster_name={MOCK_CLUSTER}&job_id={MOCK_JOB_ID}")
    assert response.status_code == 200
    data = response.json()
    assert data["job_id"] == MOCK_JOB_ID
    assert data["cluster_name"] == MOCK_CLUSTER
    assert data["log_lines"] == MOCK_LOG_LINES


def test_logs_for_job_invalid_cluster():
    """Test logs for job endpoint with invalid cluster."""
    response = client.get(f"/logs?cluster_name=invalid-cluster&job_id={MOCK_JOB_ID}")
    assert response.status_code == 422  # Validation error


def test_get_errors_attribution_from_attribution_id(mock_llm):
    """Test get errors attribution from attribution ID endpoint."""
    with patch("attribution_analyzer.server.get_attribution_from_attribution_id") as mock_get_attribution:
        mock_get_attribution.return_value = MOCK_ERROR_ATTRIBUTION_FROM_JOB_ID

        response = client.post("/errors/attribution", json={"attribution_id": MOCK_ATTRIBUTION_ID})
        assert response.status_code == 200
        data = response.json()
        assert data["attribution"] == "Test attribution"


def test_get_attribution_id():
    """Test get attribution ID endpoint."""
    with patch("attribution_analyzer.server.generate_attribution_id") as mock_generate:
        mock_generate.return_value = AttributionID(attribution_id=MOCK_ATTRIBUTION_ID)

        response = client.post("/errors/attribution_id", json={"job_id": MOCK_JOB_ID})
        assert response.status_code == 200
        data = response.json()
        assert data["attribution_id"] == MOCK_ATTRIBUTION_ID


def test_post_logs():
    """Test post logs endpoint."""
    mock_log_stream = json.dumps(
        [
            {
                "stream": {"appName": "appName"},
                "values": [
                    ["1747157665677022558", '{"body": "test log 1"}'],
                    ["1747157665677022600", '{"body": "test log 2"}'],
                ],
            },
            {
                "stream": {"appName": "appName"},
                "values": [
                    ["1747157665677022658", '{"body": "test log 3"}'],
                ],
            },
        ]
    )

    with patch("attribution_analyzer.server.append_logs") as mock_append:
        mock_append.return_value = AppLogsLen(lines_len=2)

        response = client.post(
            "/errors/logs", json={"attribution_id": MOCK_ATTRIBUTION_ID, "log_stream": mock_log_stream}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["lines_len"] == 2


def test_post_logs_invalid_json():
    """Test post logs endpoint with invalid JSON."""
    response = client.post("/errors/logs", json={"attribution_id": MOCK_ATTRIBUTION_ID, "log_stream": "invalid json"})
    assert response.status_code == 400

