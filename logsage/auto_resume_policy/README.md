# Auto-Resume-Policy

An AI-powered system for automatic error detection, attribution, and remediation of GPU cluster job failures. This system aims to reduces downtime and manual intervention in managing large GPU clusters.

## Overview

Auto-Resume-Policy is an intelligent system designed to analyze, diagnose, and automatically remediate failures in distributed training jobs running on GPU clusters. By leveraging techniques including LLM and RAG, the system can:

1. Extract error patterns from log files
2. Attribute errors to specific root causes with confidence scores
3. Recommend appropriate actions (restart or stop)
4. Identify specific nodes with hardware issues that should be cordoned



## Features

- **Error Extraction**: Uses regex and LLM analysis to identify error patterns in logs
- **Error Attribution**: Categorizes errors into:
  - Hardware issues
  - Numerical instability
  - Misconfiguration
  - Communication configuration issues 
  - Compute communication problems
  - Resource limitations
  - Data loading failures
- **Node-specific Issue Detection**: Identifies specific nodes causing failures
- **Policy Recommendations**: Suggests whether to restart jobs or stop for human intervention
- **NVIDIA Error Knowledge Base**: Includes a RAG database of NVIDIA error codes and recommended actions

## Architecture

The system follows a modular architecture with these key components:

```
                  +-------------------+
                  |                   |
                  |   Log Collection  |
                  |                   |
                  +--------+----------+
                           |
                           v
            +-------------+------------+
            |                          |
            |    Error Extraction      |<--------+
            |  (error_extraction_x.py) |         |
            |                          |         |
            +-------------+------------+         |
                          |                      |
                          v                      |
            +-------------+------------+         |
            |                          |         |
            |    Error Attribution     |         |
            | (error_attribution_x.py) |         |
            |                          |         |
            +-------------+------------+         |
                          |                      |
                          v                      |
            +-------------+------------+    +----+-------+
            |                          |    |            |
            |    RAG-Enhanced Policy   |<-->|    RAG     |
            |      Recommendation      |    | (rag.py)   |
            |                          |    |            |
            +-------------+------------+    +------------+
                          |
                          v
            +-------------+------------+
            |                          |
            |    Policy Execution      |
            |    (Restart or Stop)     |
            |                          |
            +--------------------------+
```

## Core Components

### Error Extraction (error_extraction_x.py)
- Parses application and system logs
- Uses regex and LLMs to identify error patterns
- Eliminates duplicate errors and extracts meaningful error information
- Detects if training was successfully started before the error

### Error Attribution (error_attribution_x.py)
- Analyzes extracted errors to determine root causes
- Categorizes errors into types (Hardware, Numerical Instability, Misconfiguration, etc.)
- Provides confidence scores for different error categories
- Identifies node-specific issues

### RAG Component (rag.py)
- Contains a knowledge base of NVIDIA error codes and recommended actions
- Provides context-aware information for error resolution
- Enhances the LLM's ability to provide accurate error diagnostics

### Utilities (utils.py)
- Text preprocessing functions
- Log compression utilities
- Pattern matching helpers
- Duplicate line detection

## Installation

### Prerequisites
- Python 3.8+
- NVIDIA API key for LLM access

### Setup

1. Clone the repository:
```bash
git clone https://gitlab-master.nvidia.com/helisha/auto-resume-policy.git
cd auto_resume_policy
```

2. Install the required packages:
```bash
pip install langchain-nvidia-ai-endpoints langchain-core pandas
```

3. Set your NVIDIA API key:
```bash
export NVIDIA_API_KEY="your-api-key-here" # pragma: allowlist secret
```

## Usage

### Basic Usage

To analyze a log file:

```python
from error_extraction import return_application_errors
from error_attribution import get_proposed_solution_cat

# Load log file
with open('path/to/logfile.log', 'r') as f:
  log_lines = f.readlines()

# Extract errors
errors, unique_errors, batch_list, hardware_errors, hardware_unique, tm_text, finished = return_application_errors(
  log_lines)

# Get recommended action
if len(errors) > 0:
  result = get_proposed_solution_cat(errors, [], tm_text, [], [], False)
  print(f"Recommendation: {result}")
```

## Performance Optimizations

The system includes several performance optimizations:

1. **LLM Response Caching**: Uses `lru_cache` to avoid repeated identical LLM calls
2. **Concurrent Batch Processing**: Processes batches in parallel for faster error extraction
3. **Memory-Efficient Log Processing**: Streams large log files in chunks to minimize memory usage
4. **Disk-Based Caching**: Caches RAG results based on input parameter hashes
5. **Regex Pattern Precompilation**: Improves text processing performance
6. **Similarity Score Caching**: Optimizes pattern matching with caching

## License

Copyright © 2024, NVIDIA CORPORATION. All rights reserved.

NVIDIA CORPORATION and its licensors retain all intellectual property and proprietary rights in and to this software, related documentation and any modifications thereto. Any use, reproduction, disclosure or distribution of this software and related documentation without an express license agreement from NVIDIA CORPORATION is strictly prohibited.

## Contributing

Please contact Haim for information about contributing to this project.
