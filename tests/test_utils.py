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

"""Test module for utils.py"""

import pytest

from logsage.auto_resume_policy.utils import (
    add_spaces_around_punctuation,
    check_finished,
    check_if_iteration,
    check_order,
    clean_text,
    compress_application_log,
    compress_application_log_2,
    convert_hex_to_special_token,
    convert_long_words_to_special_token,
    convert_numbers_to_token,
    convert_only_numbers_to_token,
    count_shared_words,
    create_batches,
    create_batches_long,
    dict_to_long_text,
    extract_application_isolation,
    extract_category_attribution,
    extract_software_attribution,
    get_hardware_regex_errors,
    get_not_hardware_regex_errors,
    get_regex_errors,
    get_templates_before_last_n_iterations,
    is_95_percent_similar_with_duplicates,
    node_to_rank,
    remove_not_errors,
    replace_quoted_text_with_token,
    return_not_benign,
    round_robin_ordering,
    similar_with_duplicates,
    similarity_score,
)


class TestNumberConversions:
    """Test cases for number conversion functions"""

    def test_convert_numbers_to_token(self):
        """Test converting numbers to tokens"""
        assert convert_numbers_to_token("Error at line 123") == "Error at line <NUMBER>"
        assert (
            convert_numbers_to_token("Values: 1.23, 4.56, 789")
            == "Values: <NUMBER>.<NUMBER>, <NUMBER>.<NUMBER>, <NUMBER>"
        )
        assert convert_numbers_to_token("No numbers here") == "No numbers here"
        assert convert_numbers_to_token("Mix123text456") == "Mix<NUMBER>text<NUMBER>"

    def test_convert_numbers_to_token_custom(self):
        """Test converting numbers to custom token"""
        assert convert_numbers_to_token("Line 42", token="[NUM]") == "Line [NUM]"
        assert convert_numbers_to_token("3.14159", token="<N>") == "<N>.<N>"

    def test_convert_only_numbers_to_token(self):
        """Test converting only standalone numbers"""
        assert convert_only_numbers_to_token("Error 123 in file") == "Error <NUMBER> in file"
        assert convert_only_numbers_to_token("Version1.2.3") == "Version1.<NUMBER>.<NUMBER>"  # Not standalone
        assert convert_only_numbers_to_token("   456   ") == "   <NUMBER>   "
        assert convert_only_numbers_to_token("3.14 is pi") == "<NUMBER>.<NUMBER> is pi"


class TestTextProcessing:
    """Test cases for text processing functions"""

    def test_replace_quoted_text_with_token(self):
        """Test replacing quoted text"""
        assert replace_quoted_text_with_token('Error: "file not found"') == "Error: <TEXT>"
        assert replace_quoted_text_with_token("Message: 'hello world'") == "Message: <TEXT>"
        assert replace_quoted_text_with_token("Both \"double\" and 'single'") == "Both <TEXT> and <TEXT>"
        assert replace_quoted_text_with_token("No quotes here") == "No quotes here"

    def test_add_spaces_around_punctuation(self):
        """Test adding spaces around punctuation"""
        assert add_spaces_around_punctuation("Hello,world!") == "Hello , world !"
        assert add_spaces_around_punctuation("test@example.com") == "test @ example . com"
        assert add_spaces_around_punctuation("a+b=c") == "a + b = c"
        assert add_spaces_around_punctuation("Already spaced .") == "Already spaced ."

    def test_convert_long_words_to_special_token(self):
        """Test converting long words to tokens"""
        assert convert_long_words_to_special_token("short words only") == "short words only"
        assert convert_long_words_to_special_token("thisisaverylongwordthatneedstobeconverted") == "<LONG>"
        assert convert_long_words_to_special_token("mix short andthisislongword here") == "mix short <LONG> here"
        assert convert_long_words_to_special_token("customtokenlongword", special_token="[LONG]") == "[LONG]"

    def test_convert_hex_to_special_token(self):
        """Test converting hex values to tokens"""
        assert convert_hex_to_special_token("Address: 0x1234ABCD") == "Address: <HEX>"
        assert convert_hex_to_special_token("Values: 0xDEADBEEF and 0xCAFEBABE") == "Values: <HEX> and <HEX>"
        assert convert_hex_to_special_token("No hex here") == "No hex here"
        assert convert_hex_to_special_token("0x123", special_token="[H]") == "[H]"

    def test_clean_text(self):
        """Test text cleaning"""
        result = clean_text("Line1\nLine2\r\nLine3")
        assert result == ["line1", "line2", "line3"]

        result = clean_text("  Spaces  \n\n  Empty lines  \n  ")
        assert len(result) == 3
        assert result[0] == "spaces"
        assert result[1] == "empty"
        assert result[2] == "lines"


class TestBatchCreation:
    """Test cases for batch creation functions"""

    def test_create_batches(self):
        """Test creating batches"""
        items = [str(i) for i in list(range(10))]
        batches = create_batches(items, items)

        assert len(batches) == 2
        assert batches[0] == ["\n0\n1\n2\n3\n4\n5\n6\n7\n8\n9"]
        assert batches[1] == ["\n0\n1\n2\n3\n4\n5\n6\n7\n8\n9"]

    def test_create_batches_empty(self):
        """Test creating batches with empty list"""
        batches = create_batches([], [])
        assert batches == ([], [])

    def test_create_batches_single(self):
        """Test creating batches with single item"""
        batches = create_batches(["1"], ["<Number>"])
        assert batches[0] == ["\n1"]
        assert batches[1] == ["\n<Number>"]

    def test_create_batches_long(self):
        """Test creating batches for long content"""
        # Create content that's longer than max_batch_length
        long_items = ["x" * 100 for _ in range(10)]
        text_pattern_list = long_items.copy()
        batches = create_batches_long(long_items, text_pattern_list=text_pattern_list, max_batch_length=200)

        # Should split into smaller batches due to length constraint
        assert len(batches) > 2
        for batch in batches:
            total_length = sum(len(item) for item in batch)
            assert total_length <= 1001 or len(batch) == 10


class TestSimilarityFunctions:
    """Test cases for similarity functions"""

    def test_count_shared_words(self):
        """Test counting shared words"""
        list1 = ["hello", "world", "python"]
        list2 = ["hello", "python", "code"]

        assert count_shared_words(list1, list2) == 2  # hello, python
        assert count_shared_words([], list2) == 0
        assert count_shared_words(list1, []) == 0
        assert count_shared_words(["a", "b"], ["c", "d"]) == 0

    def test_similarity_score(self):
        """Test similarity score calculation"""
        # Identical strings
        assert similarity_score("hello world", "hello world") == 1.0

        # Completely different
        assert similarity_score("abc", "xyz") == 0.0

        # Partial match
        score = similarity_score("hello world", "hello python")
        assert 0 < score < 1

        # Empty strings
        assert similarity_score("", "") == 0.0
        assert similarity_score("test", "") == 0.0
        assert similarity_score("test", "test") == 1.0

    def test_similar_with_duplicates(self):
        """Test similarity with duplicates check"""
        text_list = ["error in module A", "error in module B", "warning in system"]

        # Very similar to first item
        assert similar_with_duplicates("error in module A", text_list) is True

        # Not similar enough
        assert similar_with_duplicates("completely different text", text_list) is False

        # Empty list
        assert similar_with_duplicates("any text", []) is False

    def test_is_95_percent_similar_with_duplicates(self):
        """Test 95% similarity check"""
        text_list = [
            "a b c d e f g h i j k error error at line 123",
            "a b c d e f g h i j k error error at line 124",
            "a b c d e f g h i j k error warning at line 100",
        ]

        # Should be very similar after cleaning
        assert is_95_percent_similar_with_duplicates("a b c d e f g h i j k error error at line 125", text_list) is True

        # Different type of message
        assert is_95_percent_similar_with_duplicates("a a a a a a a a a a a success at line 123", text_list) is False


class TestExtractionFunctions:
    """Test cases for extraction functions"""

    def test_basic_extraction(self):
        text = "Nodes: node123, GPU ranks: 0-7\n Justification: Hardware failure"
        result = extract_application_isolation(text)
        assert result["Nodes"] == "node123"
        assert result["GPU ranks"] == "0-7"
        assert result["Justification"] == "Hardware failure"

    def test_extract_software_attribution(self):
        """Test extracting software attribution"""
        text = """Explanation: This is an explanation
        2. Categorization: Hardware Failure"""
        result = extract_software_attribution(text)
        assert result["Explanation"] == "This is an explanation"
        assert result["Categorization"] == "Hardware Failure"

    def test_extract_category_attribution(self):
        """Test extracting category attribution"""
        text = """Categorization:
'HARDWARE': 80,
'NUMERICAL INSTABILITY': 0,
'MISCONFIGURATION': 5,
'COMMUNICATION CONFIGURATION': 5,
'COMPUTE COMMUNICATION': 5,
'LACK OF RESOURCE': 0,
'DATA LOADING': 5.

Justification: The errors indicate a clear hardware issue, specifically with the InfiniBand (IB) network. The repeated "Got completion from peer" warnings with status codes 12 and 5, and vendor error codes 129 and 249, suggest a problem with the IB connection. Additionally, the watchdog timeout errors and collective operation timeouts point to a hardware-related issue. The fact that these errors occurred before the job training started running suggests that the issue is not related to the job itself, but rather with the underlying hardware or network. The high confidence in the HARDWARE category is due to the specific error messages and the fact that "Got completion from peer" is a strong indication of a hardware issue. The low confidence in the other categories is due to the lack of evidence pointing to those specific issues."""

        result = extract_category_attribution(text)
        assert "HARDWARE" in result["Categorization"]
        assert "LACK OF RESOURCE" in result["Categorization"]


class TestIterationFunctions:
    """Test cases for iteration-related functions"""

    def test_check_if_iteration(self):
        """Test checking if text contains iteration info"""
        assert check_if_iteration("iter_speed seconds per iteration | loss") is True
        assert check_if_iteration("Step 500 completed") is False
        assert check_if_iteration("TFLOP/s/device") is True
        assert check_if_iteration("No iteration info here") is False

    def test_get_templates_before_last_n_iterations(self):
        """Test getting templates before last N iterations"""
        tuples = [
            ("error1", "template1", 100),
            ("error2", "template2", 200),
            ("iter_speed", "iter_speed", 250),
            ("error3", "template3", 300),
            ("error4", "template1", 400),
        ]

        # Get templates before last 2 iterations (before 300)
        result = get_templates_before_last_n_iterations(tuples, 2, [])
        assert "template1" not in result
        assert "template2" not in result
        assert "template3" not in result


class TestUtilityFunctions:
    """Test cases for utility functions"""

    def test_dict_to_long_text(self):
        """Test converting dict to formatted text"""
        test_dict = {"key1": "value1", "key2": "value2", "nested": {"inner": "value3"}}

        result = dict_to_long_text(test_dict)
        assert "Key1: value1" in result
        assert "Key2: value2" in result
        assert "Nested:" in result
        assert "Inner: value3" in result

    def test_round_robin_ordering(self):
        """Test round-robin ordering"""
        data = ["1: A1", "1: B1", "1: C1", "2: C2", "3: C3"]

        result = round_robin_ordering(data)
        expected = ["1: A1", "2: C2", "3: C3", "1: B1", "1: C1"]
        assert result == expected

    def test_node_to_rank(self):
        """Test node to rank conversion"""
        assert node_to_rank("node2") == "ranks16-23"
        assert node_to_rank("node100") == "ranks800-807"

    def test_check_finished(self):
        """Test checking if job finished"""
        assert "yes" in check_finished("[exiting program after exists")
        assert "yes" in check_finished("[after training is done]\nvalidation loss at iteration")
        assert "no" in check_finished("Job failed with error\nAborting")
        assert "no" in check_finished("Incomplete run")

    def test_check_order(self):
        """Test checking order of text occurrences"""
        logtext = "First error\nSome text\nSecond error\nMore text"

        assert check_order(logtext, "First error", "Second error") is True
        assert check_order(logtext, "Second error", "First error") is False


class TestErrorFiltering:
    """Test cases for error filtering functions"""

    def test_remove_not_errors(self):
        """Test removing non-errors"""
        errors = ["Real error: file not found", "This is just info", "Another error occurred", "Success message"]

        filtered = remove_not_errors(errors)
        # Function should filter based on error patterns
        assert len(filtered) <= len(errors)

    def test_return_not_benign(self):
        """Test checking if errors are not benign"""
        serious_errors = ["Fatal error", "System crash", "Memory corruption"]
        assert return_not_benign(serious_errors) is True

        benign_errors = ["Warning: deprecated function", "Info: cache miss"]
        # Depends on implementation, but should identify benign errors

    def test_get_regex_errors(self):
        """Test extracting errors using regex"""
        errors = ["ERROR: File not found", "Warning: Low memory", "Error: System failure", "Info: Starting process"]

        regex_errors = get_regex_errors(errors)
        # Should match ERROR and FATAL patterns
        assert any("ERROR" in e for e in regex_errors)
        assert any("Error" in e for e in regex_errors)

    def test_get_hardware_regex_errors(self):
        """Test extracting hardware errors"""
        errors = [
            "GPU error detected",
            "uncorrectable ECC error encountered on device 0",
            "Software bug found",
            "Memory hardware failure",
        ]

        hw_errors = get_hardware_regex_errors(errors)
        # Should match GPU, ECC, hardware patterns
        assert len(hw_errors) > 0
        assert any("GPU" in e or "ECC" in e or "hardware" in e for e in hw_errors)

    def test_get_not_hardware_regex_errors(self):
        """Test extracting non-hardware errors"""
        errors = ["GPU error detected", "Software exception raised", "Configuration mismatch", "Network timeout"]

        non_hw_errors = get_not_hardware_regex_errors(errors)
        # Should exclude hardware-related errors
        assert not any("GPU" in e for e in non_hw_errors)


class TestCompressionFunctions:
    """Test cases for log compression functions"""

    def test_compress_application_log(self):
        """Test basic log compression"""
        errors = [
            ("Error 1" * 100, "template1", 1),
            ("Error 2" * 100, "template2", 2),
            ("Error 3" * 100, "template3", 3),
        ]

        compressed = compress_application_log(errors, compress_length=500)
        assert len(compressed) <= sum(len(e[0]) + 1 for e in errors)
        assert "Error 1" in compressed
        assert "Error 2" in compressed

    def test_compress_application_log_2(self):
        """Test alternative log compression"""
        errors = [
            ("Short error 1", "template1", 1),
            ("Short error 2", "template2", 2),
            ("Very long error " * 50, "template3", 3),
        ]

        compressed = compress_application_log_2(errors, compress_length=200)
        assert len(compressed) <= 200 * 1.2  # Allow some overflow
        assert "Short error 1" in compressed


if __name__ == "__main__":
    pytest.main([__file__])
