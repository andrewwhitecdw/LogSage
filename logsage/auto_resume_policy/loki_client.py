#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.

import json
import logging
from datetime import datetime, timedelta
from typing import NamedTuple

import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

_REQUESTS_SESSION_MAX_POOLSIZE = 100

logger = logging.getLogger(__name__)


class QueryResult(NamedTuple):
    """Results fetched from loki

    Attributes:
        log_lines: list[str]
            fetched log line bodies returned by loki query
        continuation_timestamp (float | None):
            continuation timestamp to be used in next fetch if max pages was
            reached before all log lines were returned
    """

    log_lines: list[str]
    continuation_timestamp: None


class LokiLogFetcher:
    """Fetches logs from a loki server accessible via provided loki url.

    TODO(rizzo): merge these improvements into the shared library LokiLogFetcher.
    """

    def __init__(self, loki_url="", auth_token=None, max_entries_per_request=5000):
        """Initializes a new instance of LokiLogFetcher.

        Args:
        loki_url (str): The URL of the Loki server.
        auth_token (str): The authentication token for accessing the Loki server.
        max_entries_per_request (int): The maximum number of log entries to fetch per request.

        Returns:
        None
        """
        self.loki_url = loki_url
        self.auth_token = auth_token
        self.max_entries_per_request = max_entries_per_request

        self.session = session = requests.Session()
        session.headers.update({"Content-Type": "application/json"})

        if self.auth_token is not None:
            session.headers.update({"Authorization": self.auth_token})

        self.session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(total=5, backoff_factor=0.5, status_forcelist=[403, 500]),
                pool_connections=_REQUESTS_SESSION_MAX_POOLSIZE,
                pool_maxsize=_REQUESTS_SESSION_MAX_POOLSIZE,
            ),
        )

    def fetch_logs(
        self,
        query: str = "",
        start_time: datetime = datetime.now() - timedelta(hours=24),
        end_time: datetime = datetime.now(),
        max_num_pages: int = 500,
        *,
        continuation_timestamp: None = None,
        timeout: None = timedelta(minutes=2).seconds,
    ) -> QueryResult:
        """Fetches queried logs from loki for a specific duration.

        Args:
        query (str): The query to run.
        start_time (datetime): Start time of the window for which the logs are being fetched.
        end_time (datetime): End time of the window for which the logs are being fetched.
        max_num_pages (int): Number of pages to fetch, 1 page = 5000 entries max.
        continuation_timestamp (float | None): if provided, this will be used in lieu of start_time.
        timeout (float | None): Timeout for the request in seconds.

        Returns:
        List[str]: fetched log entries.
        float: continuation timestamp to be used in next fetch.

        Raises:
        RuntimeError: In case of errors while fetching logs.
        """
        all_log_data = []
        current_start = continuation_timestamp if continuation_timestamp else start_time.timestamp()
        current_end = end_time.timestamp()

        num_page = 0
        while num_page < max_num_pages:
            params = {
                "query": query,
                "start": current_start,
                "end": current_end,
                "limit": self.max_entries_per_request,
                "direction": "forward",
            }
            logger.debug(f"Fetching logs with params: {params}")

            try:
                response = self.session.get(
                    f"{self.loki_url}/loki/api/v1/query_range",
                    params=params,
                    timeout=timeout,
                )
            except requests.exceptions.RequestException as re:
                logger.error(f"Error getting the loki logs: {re}")
                raise re

            if response is not None and response.status_code == 200:
                current_data = response.json()["data"]
                current_result = current_data["result"]

                all_log_data.extend([json.loads(item["values"][0][1])["body"] for item in current_result])

                result_size = current_data["stats"]["summary"]["totalEntriesReturned"]

                if result_size < self.max_entries_per_request:
                    break

                last_entry = current_result[-1]
                last_entry_values = last_entry["values"]
                last_value = last_entry_values[-1]
                last_value_timestamp = last_value[0]

                # Timestamp fetched from loki is 19 digits, while unix timestamps are in 10 digits.
                # We add .1 to the timestamp of the last value fetched to fetch new entries.
                current_start = (int(last_value_timestamp) / 1e9) + 0.1
                num_page += 1
            else:
                logger.error(f"Error getting the loki logs {response.text if response is not None else ''}")
                raise RuntimeError(f"Error getting the loki logs {response.text if response is not None else ''}")

        return QueryResult(
            log_lines=all_log_data,
            continuation_timestamp=current_start if num_page < max_num_pages else None,
        )
