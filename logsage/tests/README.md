# Auto-Resume-Policy Test Suite

This directory contains comprehensive tests for the `auto_resume_policy` module.

## Overview

The test suite provides extensive coverage for all major components of the auto_resume_policy system:

- **Attribution Classes**: Data models and cache implementations
- **Main Module**: CLI interface and log analysis functions
- **Server Module**: FastAPI endpoints and API functionality
- **Loki Client**: Log fetching from Loki
- **Utils Module**: Utility functions for text processing, similarity, and compression
- **Log Sage**: Attribution generation and caching
- **Error Extraction**: Error pattern detection and extraction
- **Error Attribution**: Error categorization and policy recommendations

## Test Files

| Test File | Module Tested            | Description                                              |
|-----------|--------------------------|----------------------------------------------------------|
| `test_attribution_classes.py` | `attribution_classes.py` | Tests for all data models, LRUCache, and FakeListLLM     |
| `test_server.py` | `server.py`              | Tests for all FastAPI endpoints and server configuration |
| `test_utils.py` | `utils.py`               | Tests for utility functions                              |
| `test_log_sage.py` | `server.py`              | Tests for server                                         |
| `test_error_extraction.py` | `error_extraction.py`    | Tests for error extraction logic                         |
| `attribution_tests.py` | `error_attribution.py` | Tests for error attribution logic                        |

## Contributing

When contributing to the test suite:

1. Ensure all new code has corresponding tests
2. Maintain or improve code coverage
3. Run the full test suite before submitting PR
4. Update this README if adding new test files or patterns 
