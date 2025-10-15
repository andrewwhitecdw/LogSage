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

"""Test module for attribution_classes.py"""

from collections import OrderedDict

import pytest

from logsage.auto_resume_policy.attribution_classes import (
    ADILog,
    ApplicationData,
    AppLogs,
    AppLogsLen,
    AttributionID,
    AttributionRequest,
    ErrorAttribution,
    ErrorAttributionWithJobId,
    FakeListLLM,
    JobLogsResult,
    LogsRequest,
    LRUCache,
    NewAttributionRequest,
)


class TestLRUCache:
    """Test cases for LRUCache class"""

    def test_init(self):
        """Test LRUCache initialization"""
        cache = LRUCache(capacity=3)
        assert cache.capacity == 3
        assert isinstance(cache.cache, OrderedDict)
        assert cache.length() == 0

    def test_put_and_get(self):
        """Test basic put and get operations"""
        cache = LRUCache(capacity=3)

        # Test putting and getting values
        cache.put("key1", "value1")
        cache.put("key2", "value2")

        assert cache.get("key1") == "value1"
        assert cache.get("key2") == "value2"
        assert cache.get("key3") == -1  # Non-existent key

    def test_lru_eviction(self):
        """Test LRU eviction when capacity is exceeded"""
        cache = LRUCache(capacity=3)

        # Fill cache to capacity
        cache.put("key1", "value1")
        cache.put("key2", "value2")
        cache.put("key3", "value3")

        # Access key1 to make it most recently used
        cache.get("key1")

        # Add new key, should evict key2 (least recently used)
        cache.put("key4", "value4")

        assert cache.get("key1") == "value1"
        assert cache.get("key2") == -1  # Should be evicted
        assert cache.get("key3") == "value3"
        assert cache.get("key4") == "value4"

    def test_update_existing_key(self):
        """Test updating existing key updates order"""
        cache = LRUCache(capacity=3)

        cache.put("key1", "value1")
        cache.put("key2", "value2")
        cache.put("key3", "value3")

        # Update existing key
        cache.put("key1", "new_value1")

        # Add new key, should evict key2
        cache.put("key4", "value4")

        assert cache.get("key1") == "new_value1"
        assert cache.get("key2") == -1  # Should be evicted
        assert cache.get("key3") == "value3"
        assert cache.get("key4") == "value4"

    def test_length(self):
        """Test length method"""
        cache = LRUCache(capacity=3)

        assert cache.length() == 0

        cache.put("key1", "value1")
        assert cache.length() == 1

        cache.put("key2", "value2")
        cache.put("key3", "value3")
        assert cache.length() == 3

        # Adding one more should maintain length at capacity
        cache.put("key4", "value4")
        assert cache.length() == 3

    def test_print(self, capsys):
        """Test print method"""
        cache = LRUCache(capacity=3)
        cache.put("key1", "value1")
        cache.put("key2", "value2")

        cache.print()

        captured = capsys.readouterr()
        assert "key1: value1" in captured.out
        assert "key2: value2" in captured.out


class TestApplicationData:
    """Test cases for ApplicationData class"""

    def test_init(self):
        """Test ApplicationData initialization"""
        test_data = {
            "application_errors_list_full": ["error1", "error2"],
            "application_errors_list_unique": ["error1"],
            "tm_text_unique": ["text1", "text2"],
            "finished": True,
            "application_errors_list_iteration": [("error1", 1), ("error2", 2)],
            "traceback_dict": {"error1": "traceback1"},
            "training_started": "yes",
            "iteration_patterns": [],
            "checkpoint_saved": True,
        }

        app_data = ApplicationData(**test_data)

        assert app_data.application_errors_list_full == test_data["application_errors_list_full"]
        assert app_data.application_errors_list_unique == test_data["application_errors_list_unique"]
        assert app_data.tm_text_unique == test_data["tm_text_unique"]
        assert app_data.finished == test_data["finished"]
        assert app_data.application_errors_list_iteration == test_data["application_errors_list_iteration"]
        assert app_data.traceback_dict == test_data["traceback_dict"]
        assert app_data.training_started == test_data["training_started"]
        assert app_data.checkpoint_saved == test_data["checkpoint_saved"]


class TestErrorAttribution:
    """Test cases for ErrorAttribution class"""

    def test_init_with_defaults(self):
        """Test ErrorAttribution initialization with default values"""
        error_attr = ErrorAttribution(
            auto_resume="restart",
            auto_resume_verbose="Restart the job",
            attribution="Hardware error",
            attribution_verbose="Hardware error detected on node X",
        )

        assert error_attr.application_errors_full == []
        assert error_attr.application_errors_unique == []
        assert error_attr.syslogs_errors_full == []
        assert error_attr.syslogs_errors_unique == []
        assert error_attr.auto_resume == "restart"
        assert error_attr.auto_resume_verbose == "Restart the job"
        assert error_attr.attribution == "Hardware error"
        assert error_attr.attribution_verbose == "Hardware error detected on node X"

    def test_init_with_values(self):
        """Test ErrorAttribution initialization with provided values"""
        error_attr = ErrorAttribution(
            application_errors_full=["error1", "error2"],
            application_errors_unique=["error1"],
            syslogs_errors_full=["syslog1"],
            syslogs_errors_unique=["syslog1"],
            auto_resume="stop",
            auto_resume_verbose="Stop the job for investigation",
            attribution="Configuration error",
            attribution_verbose="Invalid configuration detected",
        )

        assert error_attr.application_errors_full == ["error1", "error2"]
        assert error_attr.application_errors_unique == ["error1"]
        assert error_attr.syslogs_errors_full == ["syslog1"]
        assert error_attr.syslogs_errors_unique == ["syslog1"]
        assert error_attr.auto_resume == "stop"


class TestErrorAttributionWithJobId:
    """Test cases for ErrorAttributionWithJobId class"""

    def test_init(self):
        """Test ErrorAttributionWithJobId initialization"""
        error_attr = ErrorAttributionWithJobId(
            application_errors_full=["error1"],
            auto_resume="restart",
            auto_resume_verbose="Restart the job",
            attribution="Hardware error",
            attribution_verbose="Hardware error on node",
            job_id="12345",
        )

        assert error_attr.job_id == "12345"
        assert error_attr.application_errors_full == ["error1"]
        assert error_attr.auto_resume == "restart"


class TestJobLogsResult:
    """Test cases for JobLogsResult class"""

    def test_init_with_defaults(self):
        """Test JobLogsResult initialization with defaults"""
        result = JobLogsResult(job_id=12345, cluster_name="cluster1")

        assert result.job_id == 12345
        assert result.cluster_name == "cluster1"
        assert result.log_lines == []

    def test_init_with_log_lines(self):
        """Test JobLogsResult initialization with log lines"""
        log_lines = ["log line 1", "log line 2"]
        result = JobLogsResult(job_id=12345, cluster_name="cluster1", log_lines=log_lines)

        assert result.job_id == 12345
        assert result.cluster_name == "cluster1"
        assert result.log_lines == log_lines


class TestAppLogs:
    """Test cases for AppLogs class"""

    def test_init_default(self):
        """Test AppLogs initialization with default"""
        app_logs = AppLogs()
        assert app_logs.lines == []

    def test_init_with_lines(self):
        """Test AppLogs initialization with lines"""
        lines = ["line1", "line2", "line3"]
        app_logs = AppLogs(lines=lines)
        assert app_logs.lines == lines


class TestADILog:
    """Test cases for ADILog class"""

    def test_init_default(self):
        """Test ADILog initialization with default"""
        adi_log = ADILog()
        assert adi_log.data == []

    def test_init_with_data(self):
        """Test ADILog initialization with data"""
        data = [{"key": "value"}, {"key2": "value2"}]
        adi_log = ADILog(data=data)
        assert adi_log.data == data


class TestAttributionID:
    """Test cases for AttributionID class"""

    def test_init(self):
        """Test AttributionID initialization"""
        attr_id = AttributionID(attribution_id="test-id-123")
        assert attr_id.attribution_id == "test-id-123"


class TestAttributionRequest:
    """Test cases for AttributionRequest class"""

    def test_init(self):
        """Test AttributionRequest initialization"""
        req = AttributionRequest(attribution_id="test-id-456")
        assert req.attribution_id == "test-id-456"


class TestAppLogsLen:
    """Test cases for AppLogsLen class"""

    def test_init(self):
        """Test AppLogsLen initialization"""
        logs_len = AppLogsLen(lines_len=100)
        assert logs_len.lines_len == 100


class TestLogsRequest:
    """Test cases for LogsRequest class"""

    def test_init(self):
        """Test LogsRequest initialization"""
        req = LogsRequest(attribution_id="test-id-789", log_stream="application")
        assert req.attribution_id == "test-id-789"
        assert req.log_stream == "application"


class TestNewAttributionRequest:
    """Test cases for NewAttributionRequest class"""

    def test_init(self):
        """Test NewAttributionRequest initialization"""
        req = NewAttributionRequest(job_id="job-123")
        assert req.job_id == "job-123"


class TestFakeListLLM:
    """Test cases for FakeListLLM class"""

    def test_init(self):
        """Test FakeListLLM initialization"""
        batch_responses = [["response1", "response2"], ["response3"]]
        invoke_response = ["invoke1", "invoke2"]

        fake_llm = FakeListLLM(batch_responses, invoke_response)

        assert fake_llm._batch_responses == batch_responses
        assert fake_llm._invoke_response == invoke_response
        assert fake_llm._batch_stage == 0
        assert fake_llm._invoke_stage == 0

    def test_batch(self):
        """Test batch method"""
        batch_responses = [["batch1", "batch2"], ["batch3"]]
        invoke_response = ["invoke1"]

        fake_llm = FakeListLLM(batch_responses, invoke_response)

        # First batch call
        result1 = fake_llm.batch(["input1", "input2"])
        assert result1 == ["batch1", "batch2"]
        assert fake_llm._batch_stage == 1

        # Second batch call
        result2 = fake_llm.batch(["input3"])
        assert result2 == ["batch3"]
        assert fake_llm._batch_stage == 2

    def test_invoke(self):
        """Test invoke method"""
        batch_responses = [["batch1"]]
        invoke_response = ["invoke1", "invoke2", "invoke3"]

        fake_llm = FakeListLLM(batch_responses, invoke_response)

        # First invoke call
        result1 = fake_llm.invoke("input1")
        assert result1 == "invoke1"
        assert fake_llm._invoke_stage == 1

        # Second invoke call
        result2 = fake_llm.invoke("input2")
        assert result2 == "invoke2"
        assert fake_llm._invoke_stage == 2

    def test_batch_with_config(self):
        """Test batch method with config parameter"""
        batch_responses = [["response1"]]
        invoke_response = []

        fake_llm = FakeListLLM(batch_responses, invoke_response)

        config = {"temperature": 0.5}
        result = fake_llm.batch(["input"], config=config)
        assert result == ["response1"]

    def test_invoke_with_config(self):
        """Test invoke method with config parameter"""
        batch_responses = []
        invoke_response = ["response1"]

        fake_llm = FakeListLLM(batch_responses, invoke_response)

        config = {"temperature": 0.5}
        result = fake_llm.invoke("input", config=config)
        assert result == "response1"


if __name__ == "__main__":
    pytest.main([__file__])
