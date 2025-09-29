# Auto-Resume-Policy

An AI-driven system for extracting errors from AI training job logs, attributing root causes,
and recommending auto-resume policies. It reduces downtime and manual intervention
for large GPU clusters by analyzing logs, classifying failure, and suggesting whether to restart a job,
stop it for investigation, and/or temporal isolating faulty GPU nodes.

## Overview

Auto-Resume-Policy analyzes SLURM job logs using classical parsing and NVIDIA LLMs to:

1. Extract and de-duplicate error patterns
2. Attribute errors to root causes with confidence
3. Recommend actions (restart/stop)
4. Identify nodes or ranks likely responsible for failures

Main modules:
- `error_extraction.py`: Extracts application errors and key traces
- `error_attribution.py`: Assigns error categories and recommends actions
- `log_sage.py`: Glue utilities for e2e process
- `loki_client.py`: Loki client to fetch logs by job and cluster
- `server.py`: FastAPI service exposing the analysis as HTTP endpoints
- `config.py`: Strongly-typed settings via environment variables
- `attribution_classes.py`: Pydantic models for requests/responses
- `utils.py`, `prompts.py`: Helper utilities and LLM prompts

## Architecture

High-level flow:

1. A client calls the API to create an `attribution_id` for a job
2. Logs for that job are fetched from Loki or pushed to the API
3. The service parses and aggregates log lines per `attribution_id`
4. The LLM is invoked (with heuristics) to produce error attribution and policy
5. The client retrieves the final attribution using the `attribution_id`

API flow:

```
Client ── create attribution_id ──▶ API (server.py)
        ◀────────── id ───────────
Client ── push/fetch logs ───────▶ API ▷ parse & store (log_sage.py)
Client ── request attribution ───▶ API ▷ LLM (ChatNVIDIA) ▷ result
        ◀──────── attribution ───
```

## Configuration

The service reads configuration from environment variables (via `config.py`). A `LOGSAGE_` prefix is used by default, but some fields override the prefix for convenience.

- `NVIDIA_API_KEY` (required in production): API key for NVIDIA AI Endpoints
- `LOKI_URL` (optional): Loki base URL, default `https://otys-cs-logs.nvidia.com`
- `LOKI_AUTH_TOKEN` (optional): Bearer token used by `loki_client.py`
- `LOGSAGE_MAX_JOB_AGE_DAYS` (optional): Days to look back for logs; default `7`
- `FAST_API_ROOT_PATH` (optional): Root path behind a proxy; default empty
- `LOGSAGE_DEBUG` (optional): `true`/`false`; default `true` locally, set `false` in production

Notes:
- `Settings` also supports `LOGSAGE_MAX_JOB_AGE_DAYS`, `LOGSAGE_DEBUG`, etc. See `config.py` for details.
- In production (`DEBUG=false`), the service validates that `NVIDIA_API_KEY` and `LOKI_AUTH_TOKEN` are present.

## Run

Run the API server locally:

```bash
# Option 1: helper script
python -m logsage.auto_resume_policy.run_server
# or
python logsage/auto_resume_policy/run_server.py

# Option 2: uvicorn directly
uvicorn logsage.auto_resume_policy.server:app --host 0.0.0.0 --port 8000 --reload
```

Useful URLs once running:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- OpenAPI JSON: `http://localhost:8000/openapi.json`

## API Reference (server.py)

### Health

GET `/healthz`
- Returns: `{ "status": "OK" }`

GET `/version`
- Returns basic version info: `{ version, api, python }`

### Logs

GET `/logs`
- Purpose: Fetch SLURM job logs from Loki
- Query params:
  - `cluster_name`: one of `cw-dfw`, `cw-pdx`, `aws-iad`
  - `job_id`: string (SLURM job ID)
- Response (`JobLogsResult`):
  - `job_id`: int (server coerces from string)
  - `cluster_name`: string
  - `log_lines`: list[str] (flattened `body` lines from Loki)

### Error Analysis

POST `/errors/attribution_id`
- Purpose: Generate a unique `attribution_id` for a job
- Body (`NewAttributionRequest`):
  - `job_id`: string
- Response (`AttributionID`):
  - `attribution_id`: string

POST `/errors/logs`
- Purpose: Submit log streams for later analysis under an `attribution_id`
- Body (`LogsRequest`):
  - `attribution_id`: string
  - `log_stream`: string containing JSON (see structure below)
- Response (`AppLogsLen`):
  - `lines_len`: int (number of ingested log lines)

POST `/errors/attribution`
- Purpose: Run LLM-driven error attribution using a previously generated `attribution_id`
- Body (`AttributionRequest`):
  - `attribution_id`: string
- Response (`ErrorAttribution` as declared; implementation includes job_id):
  - `application_errors_full`: list
  - `application_errors_unique`: list
  - `syslogs_errors_full`: list
  - `syslogs_errors_unique`: list
  - `auto_resume`: string (policy suggestion)
  - `auto_resume_verbose`: string
  - `attribution`: string (summary)
  - `attribution_verbose`: string (detailed analysis)
  - `job_id`: string (present in implementation)

### Typical Workflow

1. Create an attribution ID for your job: `POST /errors/attribution_id`
2. Ingest logs for that ID via `POST /errors/logs` (or fetch using `GET /logs` and then POST them)
3. Request analysis: `POST /errors/attribution`
4. Inspect `auto_resume`, `attribution`, and error lists to decide next actions

### Authentication & Security

- No authentication is currently enforced by the service
- In production, set `DEBUG=false` and ensure `NVIDIA_API_KEY` are configured
- Consider adding an API key gateway or proxy before exposing publicly

## Notes on Models

Defined in `attribution_classes.py`:
- `NewAttributionRequest`: `{ job_id: str }`
- `AttributionID`: `{ attribution_id: str }`
- `LogsRequest`: `{ attribution_id: str, log_stream: str }`
- `AppLogsLen`: `{ lines_len: int }`
- `ErrorAttribution` / `ErrorAttributionWithJobId`:
  - `application_errors_full`, `application_errors_unique`
  - `syslogs_errors_full`, `syslogs_errors_unique`
  - `auto_resume`, `auto_resume_verbose`
  - `attribution`, `attribution_verbose`
  - `job_id` (with `ErrorAttributionWithJobId`)
- `JobLogsResult`: `{ job_id: int, cluster_name: str, log_lines: list[str] }`

## License

SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
