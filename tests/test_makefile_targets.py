import subprocess
import re
import pytest


def test_makefile_test_html_no_duplicate_arguments():
    """Verify that the test-html target does not pass tests directory twice."""
    with open("Makefile") as f:
        makefile_content = f.read()

    # Find the test-html target and extract its recipe lines
    lines = makefile_content.split("\n")
    in_test_html = False
    test_html_command = None

    for line in lines:
        if line.startswith("test-html:"):
            in_test_html = True
            continue
        if in_test_html:
            if line.startswith("\t") and "pytest" in line:
                test_html_command = line.strip()
                break
            elif line and not line.startswith("\t"):
                break

    assert test_html_command is not None, "Could not find pytest command in test-html target"

    # Check that 'tests' appears only once as a positional argument
    parts = test_html_command.split()
    tests_positions = [i for i, part in enumerate(parts) if part == "tests"]

    assert len(tests_positions) == 1, (
        f"'tests' directory appears {len(tests_positions)} times in test-html command: \"{test_html_command}\". "
        f"Expected exactly 1 occurrence."
