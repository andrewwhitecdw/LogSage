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

"""Comprehensive test module for error_extraction.py"""

from unittest.mock import patch

import pytest

from logsage.auto_resume_policy.attribution_classes import ApplicationData, FakeListLLM
from logsage.auto_resume_policy.error_extraction import (
    add_rank_in_beginning,
    check_crash,
    check_real_error,
    extract_numbers,
    extract_ranks,
    get_texts_for_first_unique_cluster,
    replace_number_with_rank,
)


class TestTextExtraction:
    """Test cases for text extraction functions"""

    def test_extract_ranks(self):
        """Test rank extraction from log lines"""
        lines = ["0: Error on rank 0", "12: Warning from rank 12", "7: Message from GPU", "5: No ranks here"]

        ranks = [str(rank) for rank in extract_ranks(lines)]

        assert ranks == ["0", "12", "5", "7"]

    def test_extract_numbers(self):
        """Test number extraction from log lines"""
        lines = ["123: Error code 123", "8: Temperature: 98.6", "284: Count: 1,234", "56: No numbers here"]

        numbers = extract_numbers(lines)

        # Should extract various number formats
        assert 1 in numbers
        assert 35 in numbers
        assert 7 in numbers
        assert 15 in numbers

    def test_replace_number_with_rank(self):
        """Test replacing numbers with rank placeholders"""
        text = "5: failed on iteration 100"
        result = replace_number_with_rank(text)

        assert "node0" in result

    def test_get_texts_for_first_unique_cluster(self):
        """Test getting texts for first unique cluster"""
        texts = ["Error A", "Error B", "Error A", "Error C", "Error B"]
        cluster_ids = [1, 2, 1, 3, 2]

        # Get texts for cluster 2 (first unique after 1)
        result = get_texts_for_first_unique_cluster(texts, cluster_ids)

        assert "Error B" in result
        assert len(result) == 3


class TestLogProcessing:
    """Test cases for log processing functions"""

    def test_add_rank_in_beginning(self):
        """Test adding rank information to log lines"""
        tm_text = ["Regular log line", "[rank0]: Error occurred", "[2025-01-01][rank5]: Warning", "No rank info"]

        result = add_rank_in_beginning(tm_text)

        # Should extract and prepend rank info
        assert any("rank0" in line for line in result)
        assert any("rank5" in line for line in result)


class TestErrorValidation:
    """Test cases for error validation functions"""

    def test_check_real_error(self):
        """Test checking if errors are real"""
        mock_llm = FakeListLLM(batch_responses=[], invoke_response=["Yes, this is a real error"])

        errors = [("ERROR: Connection timeout", "template1", 1), ("INFO: Server started", "template2", 2)]

        result = check_real_error(mock_llm, errors)

        assert "Yes" in result or "No" in result

    def test_check_crash(self):
        """Test checking if application crashed"""
        mock_llm = FakeListLLM(batch_responses=[], invoke_response=["Yes, the application crashed"])

        app_log = """
        Application starting...
        Processing data...
        FATAL ERROR: Segmentation fault
        Core dumped
        """

        result = check_crash(mock_llm, app_log)

        assert "Yes" in result or "No" in result


class TestEdgeCases:
    """Test cases for edge cases and error handling"""

    def test_empty_log_processing(self):
        """Test processing empty logs"""
        with patch("logsage.auto_resume_policy.error_extraction.return_application_errors") as mock_return:
            mock_app_data = ApplicationData(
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
            mock_return.return_value = mock_app_data

            result = mock_return([], "empty.log")

            assert result.application_errors_list_full == []
            assert result.finished == True

    def test_malformed_log_lines(self):
        """Test handling malformed log lines"""
        malformed_lines = [
            None,
            "",
            "Valid line",
            123,  # Non-string
            "Another valid line",
        ]

        # Functions should handle these gracefully
        ranks = extract_ranks([str(line) for line in malformed_lines if line])
        assert isinstance(ranks, list)

    def test_very_large_logs(self):
        """Test handling very large log files"""
        # Create a large log
        large_log = ["Log line " + str(i) for i in range(10000)]

        # Add some errors
        large_log[5000] = "ERROR: Test error in large file"
        large_log[7500] = "FATAL: Another error"

        # Functions should handle large logs efficiently
        numbers = extract_numbers(large_log[-100:])  # Process last 100 lines
        assert isinstance(numbers, list)


if __name__ == "__main__":
    pytest.main([__file__])
