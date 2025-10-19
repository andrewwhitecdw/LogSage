# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import Mock, patch

import pytest
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from logsage.auto_resume_policy.attribution_classes import (
    ApplicationData,
    AppLogs,
    AppLogsLen,
    AttributionID,
    ErrorAttribution,
    ErrorAttributionWithJobId,
)
from logsage.auto_resume_policy.log_sage import (
    append_logs,
    attributionid_jobid_dict,
    generate_attribution_id,
    get_attribution_from_attribution_id,
    get_attribution_from_logs,
    logs_dict,
)

# Test data
MOCK_JOB_ID = "12345"
MOCK_ATTRIBUTION_ID = "test-attribution-id"
MOCK_LOG_LINES = ["test log line 1", "test log line 2"]
MOCK_ERROR_ATTRIBUTION = ErrorAttribution(
    application_errors_full=["error1", "error2"],
    application_errors_unique=["error1"],
    syslogs_errors_full=[],
    syslogs_errors_unique=[],
    auto_resume="Test auto resume",
    auto_resume_verbose="Test auto resume verbose",
    attribution="Test attribution",
    attribution_verbose="Test attribution verbose",
)
MOCK_ERROR_ATTRIBUTION_WITH_JOB_ID = ErrorAttributionWithJobId(
    application_errors_full=["error1", "error2"],
    application_errors_unique=["error1"],
    syslogs_errors_full=[],
    syslogs_errors_unique=[],
    auto_resume="Test auto resume",
    auto_resume_verbose="Test auto resume verbose",
    attribution="Test attribution",
    attribution_verbose="Test attribution verbose",
    job_id=MOCK_JOB_ID,
)


@pytest.fixture
def mock_llm():
    """Fixture to provide mock LLM instance."""
    return Mock(spec=ChatNVIDIA)


@pytest.fixture
def mock_return_application_errors():
    """Fixture to mock return_application_errors function."""
    with patch("logsage.auto_resume_policy.log_sage.return_application_errors") as mock:
        mock.return_value = ApplicationData(
            application_errors_list_full=[("error1", "pattern1", 0), ("error2", "pattern2", 1)],
            application_errors_list_unique=["error1"],
            tm_text_unique=["error1"],
            finished=True,
            application_errors_list_iteration=[("error1", "pattern1", 0), ("error2", "pattern2", 1)],
            traceback_dict={},
            training_started="no",
            iteration_patterns=[],
            checkpoint_saved=True,
        )
        yield mock


@pytest.fixture
def mock_get_proposed_solution_cat():
    """Fixture to mock get_proposed_solution_cat function."""
    with patch("logsage.auto_resume_policy.log_sage.get_proposed_solution_cat") as mock:
        mock.return_value = (
            "Test auto resume",  # auto-resume test
            "Test auto resume verbose",  # auto-resume verbose test
            "Test attribution",  #  # attribution test
            "Test attribution verbose",  # attribution verbose test
            "Test training started",  # training started test
        )
        yield mock


def test_get_attribution_from_logs_success(mock_llm, mock_return_application_errors, mock_get_proposed_solution_cat):
    """Test successful attribution extraction from logs."""
    result = get_attribution_from_logs(
        mock_llm,
        MOCK_LOG_LINES,
        [],  # syslogs_lines
        [],  # participated_hosts
    )

    assert isinstance(result, ErrorAttribution)
    assert result.attribution == "Test attribution"
    assert result.application_errors_full == ["error1", "error2"]
    assert result.application_errors_unique == ["error1"]
    mock_return_application_errors.assert_called_once()
    mock_get_proposed_solution_cat.assert_called_once()


def test_get_attribution_from_logs_no_errors(mock_llm, mock_return_application_errors):
    """Test attribution extraction when no errors are found."""
    mock_return_application_errors.return_value = ApplicationData(
        application_errors_list_full=[],
        application_errors_list_unique=[],
        tm_text_unique=[],
        finished=True,
        application_errors_list_iteration=[],
        traceback_dict={},
        training_started="no",
        iteration_patterns=[],
        checkpoint_saved=True,
    )

    result = get_attribution_from_logs(
        mock_llm,
        MOCK_LOG_LINES,
        [],  # syslogs_lines
        [],  # participated_hosts
    )

    assert isinstance(result, ErrorAttribution)
    assert result.auto_resume == "Errors not found"
    assert not result.application_errors_full
    assert not result.application_errors_unique


def test_get_attribution_from_logs_error(mock_llm, mock_return_application_errors):
    """Test error handling in attribution extraction."""
    mock_return_application_errors.side_effect = Exception("Test error")

    with pytest.raises(Exception) as exc_info:
        get_attribution_from_logs(
            mock_llm,
            MOCK_LOG_LINES,
            [],  # syslogs_lines
            [],  # participated_hosts
        )

    assert str(exc_info.value) == "Test error"


def test_get_attribution_from_attribution_id_success(
    mock_llm, mock_return_application_errors, mock_get_proposed_solution_cat
):
    """Test successful attribution extraction from attribution ID."""
    # Setup test data
    logs_dict[MOCK_ATTRIBUTION_ID] = MOCK_LOG_LINES
    attributionid_jobid_dict[MOCK_ATTRIBUTION_ID] = MOCK_JOB_ID

    result = get_attribution_from_attribution_id(mock_llm, MOCK_ATTRIBUTION_ID)

    assert isinstance(result, ErrorAttributionWithJobId)
    assert result.attribution == "Test attribution"
    assert result.job_id == MOCK_JOB_ID
    assert result.application_errors_full == ["error1", "error2"]
    assert result.application_errors_unique == ["error1"]

    # Verify cleanup
    assert MOCK_ATTRIBUTION_ID not in logs_dict
    assert MOCK_ATTRIBUTION_ID not in attributionid_jobid_dict


def test_get_attribution_from_attribution_id_invalid_id(mock_llm):
    """Test attribution extraction with invalid attribution ID."""
    result = get_attribution_from_attribution_id(mock_llm, "invalid-id")

    assert isinstance(result, ErrorAttributionWithJobId)
    assert result.auto_resume == "Bad jobid"
    assert result.attribution == "Bad jobid"
    assert result.job_id == "Bad jobid"
    assert not result.application_errors_full
    assert not result.application_errors_unique


def test_generate_attribution_id_success():
    """Test successful attribution ID generation."""
    result = generate_attribution_id(MOCK_JOB_ID)

    assert isinstance(result, AttributionID)
    assert result.attribution_id in logs_dict
    assert result.attribution_id in attributionid_jobid_dict
    assert attributionid_jobid_dict[result.attribution_id] == MOCK_JOB_ID
    assert logs_dict[result.attribution_id] == []


def test_generate_attribution_id_error():
    """Test error handling in attribution ID generation."""
    with patch("uuid.uuid4", side_effect=Exception("Test error")):
        with pytest.raises(Exception) as exc_info:
            generate_attribution_id(MOCK_JOB_ID)

        assert str(exc_info.value) == "Test error"


def test_append_logs_success():
    """Test successful log appending."""
    # Setup test data
    attribution_id = generate_attribution_id(MOCK_JOB_ID).attribution_id
    app_logs = AppLogs(lines=MOCK_LOG_LINES)

    result = append_logs(attribution_id, app_logs)

    assert isinstance(result, AppLogsLen)
    assert result.lines_len == len(MOCK_LOG_LINES)
    assert logs_dict[attribution_id] == MOCK_LOG_LINES


def test_append_logs_invalid_id():
    """Test log appending with invalid attribution ID."""
    result = append_logs("invalid-id", AppLogs(lines=MOCK_LOG_LINES))

    assert isinstance(result, AppLogsLen)
    assert result.lines_len == 0


def test_append_logs_error():
    """Test error handling in log appending."""
    # Setup test data
    attribution_id = generate_attribution_id(MOCK_JOB_ID).attribution_id

    with pytest.raises(Exception) as exc_info:
        append_logs(attribution_id, {})

    assert str(exc_info.value) == "'dict' object has no attribute 'lines'"


@pytest.fixture(autouse=True)
def cleanup():
    """Cleanup fixture to reset global state between tests."""
    yield
    logs_dict.clear()
    attributionid_jobid_dict.clear()
