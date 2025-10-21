import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import pandas as pd
import requests

from logsage.fetcher.es_client import index_data_to_es

# TODO: read the following from config file:
# - url_notifications (default: "http://warthog-notifications:8080/notifications")
# - url_job_status (default: "http://job-manager:8080/job_status/{job_id}?job_attempt_index={job_attempt}")
# - project (default: "sandbox-ohazai-logsage-test2")
# - version (default: "0.1.0")
# - upload flag (default: True)
# - output file names (default: "logsage_post_notifications.csv" and "logsage_output.csv")


# Set the API endpoints
# url_notifications = "http://localhost:8082/notifications"
url_notifications = "http://warthog-notifications:8080/notifications"
# url_job_status = "http://localhost:8081/job_status"
url_job_status = f"http://job-manager:8080/job_status/{job_id}?job_attempt_index={job_attempt}"

# For local dev
# kubectl -n ai-efficiency-aws-iad-prod port-forward svc/job-manager 8081:8080
# kubectl -n ai-efficiency-aws-iad-prod port-forward svc/warthog-notifications 8082:8080

# API query limits
NOTIFICATIONS_LIMIT = 1000
WINDOW_SIZE_HOURS = 1

# Recommendation mapping
RECOMMENDATION_MAPPING = {
    "RESTART IMMEDIATE": "RESTART",
    "STOP - DONT RESTART IMMEDIATE": "STOP",
    "Errors not found": "ERRORS NOT FOUND",
    "Shuffling ambiguous nodes:": "TEMPORAL ISOLATION",
}

# Column rename mapping for process_notifications_df
COLUMN_RENAME_MAPPING = {
    "LogSage recommendation": "logsage_recommendation",
    "prev_LogSage recommendation": "prev_job_logsage_recommendation",
    "LogSage explanation": "logsage_text",
    "prev_LogSage explanation": "prev_job_logsage_text",
    "start_time": "slurm_start_time",
    "end_time": "slurm_end_time",
}

# Columns to select for TP/FP analysis
TP_FP_COLUMNS = [
    "job_id",
    "job_attempt_index",
    "job_name",
    "cluster",
    "num_checkpoints",
    "prev_job_logsage_recommendation",
    "logsage_recommendation",
    "prev_job_logsage_text",
    "logsage_text",
    "slurm_start_time",
    "slurm_end_time",
    "total_gpu_count",
]


def get_job_info(job_id, job_attempt):
    """Query the job status API and extract job information.

    Args:
        job_id: The job ID to query
        job_attempt: The job attempt index

    Returns:
        pd.Series: Series containing job information

    Raises:
        requests.HTTPError: If the API returns an error status code
        requests.RequestException: If there's a connection error
        ValueError: If the API response is not valid JSON
    """
    url = f"{url_job_status}/{job_id}?job_attempt_index={job_attempt}"

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    job_name = data.get("job_name", None)
    cluster = data.get("cluster", None)
    checkpoints = data.get("checkpoints", [])
    allocated_nodes = data.get("allocated_node_list", [])
    start_time = data.get("start_time", None)
    end_time = data.get("end_time", None)
    total_gpu_count = data.get("total_gpu_count", 0)

    return pd.Series(
        {
            "job_id": job_id,
            "job_attempt_index": job_attempt,
            "job_name": job_name,
            "cluster": cluster,
            "num_checkpoints": len(checkpoints) if isinstance(checkpoints, list) else 0,
            "allocated_nodes": ",".join(allocated_nodes),
            "start_time": start_time,
            "end_time": end_time,
            "total_gpu_count": total_gpu_count,
        }
    )


def fetch_job_info_parallel(df, max_workers=10):
    """Fetch job info for all jobs in the DataFrame using parallel execution.

    Args:
        df (pd.DataFrame): DataFrame with 'jobid' and 'job_attempt' columns
        max_workers (int): Number of parallel workers (default: 10)

    Returns:
        pd.DataFrame: DataFrame with job info for each job

    Raises:
        RuntimeError: If any job info fetch fails. Execution stops on first failure.
                     All pending requests are cancelled.
    """
    num_jobs = len(df)
    print(f"Fetching info for {num_jobs} jobs with {max_workers} workers")

    # Prepare list to store results
    results = []

    # Use ThreadPoolExecutor for parallel job info retrieval
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all jobs for processing
        future_to_row = {
            executor.submit(get_job_info, row["jobid"], row["job_attempt"]): idx for idx, row in df.iterrows()
        }

        # Process completed futures
        for future in as_completed(future_to_row):
            row_idx = future_to_row[future]
            try:
                result = future.result()
                results.append((row_idx, result))
            except Exception as e:
                job_info = df.iloc[row_idx]
                error_msg = (
                    f"\nFailed to fetch job info for job {job_info['jobid']} "
                    f"(attempt {job_info['job_attempt']}) at index {row_idx}.\n"
                    f"Error: {type(e).__name__}: {e}\n"
                )
                print(f"\n{'=' * 60}")
                print("ERROR: Job Info Fetch Failed")
                print("=" * 60)
                print(error_msg)

                # Cancel any pending futures
                for pending_future in future_to_row:
                    if not pending_future.done():
                        pending_future.cancel()

                # Re-raise the exception to stop execution
                raise RuntimeError(error_msg) from e

    # Sort results by original index to maintain order
    results.sort(key=lambda x: x[0])

    # Extract just the Series objects
    df_results = pd.DataFrame([result[1] for result in results])

    return df_results


def process_notification_items(notifications):
    """Process notification items and extract LogSage output.

    Args:
        notifications (dict): The notifications response from the API

    Returns:
        tuple: Four lists (jobids, policies, explanations, attempts)
    """
    list_jobid, list_policy, list_explanation, list_attempt = [], [], [], []

    for item in notifications["items"]:
        if (
            "STOP -" in item["message"]
            or "RESTART IMMEDIATE" in item["message"]
            or "Shuffling" in item["message"]
            or "Errors not found" in item["message"]
        ):
            print("job_id: ", item["job_id"])

            result = ""
            # Extract everything after "Logsage output:"
            match = re.search(r"Logsage output:\s*(.*)", item["message"], re.DOTALL)

            if match:
                result = match.group(1)
                # print("result: ", result.strip())
            else:
                print("No match found.")

            list_jobid.append(item["job_id"])
            list_policy.append(result.split("\n")[0])
            list_explanation.append(result.split("\n")[1])
            list_attempt.append(item["template_data"]["job_attempt_index"])

    return list_jobid, list_policy, list_explanation, list_attempt


def fetch_notifications_for_window(created_after, created_before, limit=NOTIFICATIONS_LIMIT):
    """Fetch notifications for a specific time window.

    Args:
        created_after (str): Start time in ISO format with Z suffix
        created_before (str): End time in ISO format with Z suffix
        limit (int): Maximum number of notifications to fetch

    Returns:
        dict: Notifications response from API

    Raises:
        requests.HTTPError: If the API returns an error status code
        requests.RequestException: If there's a connection error
        ValueError: If the API response is not valid JSON
    """
    print("fetching from", created_after, "to", created_before)

    # Query parameters for time window
    params = {"created_after": created_after, "created_before": created_before, "limit": limit}

    response = requests.get(url_notifications, params=params, timeout=30)
    response.raise_for_status()

    notifications = response.json()

    if len(notifications["items"]) == limit:
        print("Limit exceeded")

    n_notifications = len(notifications["items"])
    print("fetched:", n_notifications, "notifications")

    return notifications


def collect_notifications_data(
    start_time, end_time, window_hours=WINDOW_SIZE_HOURS, limit=NOTIFICATIONS_LIMIT, max_workers=10
):
    """Collect notification data across multiple time windows using parallel execution.

    Args:
        start_time (datetime): Start time for fetching notifications
        end_time (datetime): End time for fetching notifications
        window_hours (int): Size of each time window in hours
        limit (int): Maximum notifications per window
        max_workers (int): Number of parallel workers for fetching

    Returns:
        pd.DataFrame: DataFrame with notification data including mapped recommendations

    Raises:
        RuntimeError: If any notification fetch fails. Execution stops on first failure.
    """
    delta = timedelta(hours=window_hours)

    # Generate all time windows upfront
    windows = []
    current_time = start_time
    while current_time < end_time:
        created_after = current_time.isoformat() + "Z"
        created_before = (current_time + delta).isoformat() + "Z"
        windows.append((created_after, created_before))
        current_time += delta

    print(f"Fetching notifications for {len(windows)} time windows with {max_workers} workers")

    # Use ThreadPoolExecutor for parallel window fetching
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all windows for processing
        future_to_window = {
            executor.submit(fetch_notifications_for_window, window[0], window[1], limit): idx
            for idx, window in enumerate(windows)
        }

        # Process completed futures
        for future in as_completed(future_to_window):
            window_idx = future_to_window[future]
            try:
                notifications = future.result()
                if notifications:
                    results.append((window_idx, notifications))
            except Exception as e:
                window = windows[window_idx]
                error_msg = (
                    f"\nFailed to fetch notifications for window {window[0]} to {window[1]}.\n"
                    f"Error: {type(e).__name__}: {e}\n"
                )
                print(f"\n{'=' * 60}")
                print("ERROR: Notification Fetch Failed")
                print("=" * 60)
                print(error_msg)

                # Cancel any pending futures
                for pending_future in future_to_window:
                    if not pending_future.done():
                        pending_future.cancel()

                # Re-raise the exception to stop execution
                raise RuntimeError(error_msg) from e

    # Sort results by window index to maintain chronological order
    results.sort(key=lambda x: x[0])

    # Process all notifications in order
    list_jobid, list_policy, list_explanation, list_attempt = [], [], [], []
    for _, notifications in results:
        # Process notification items
        jobids, policies, explanations, attempts = process_notification_items(notifications)

        # Extend the main lists
        list_jobid.extend(jobids)
        list_policy.extend(policies)
        list_explanation.extend(explanations)
        list_attempt.extend(attempts)

    # Create the DataFrame
    df = pd.DataFrame(
        {
            "jobid": list_jobid,
            "job_attempt": list_attempt,
            "LogSage recommendation": list_policy,
            "LogSage explanation": list_explanation,
        }
    )

    # Map recommendation values
    df["LogSage recommendation"] = df["LogSage recommendation"].map(RECOMMENDATION_MAPPING)

    return df


def fetch_notifications(start_time, end_time):
    """Fetch notifications from the API between start_time and end_time in hourly windows.

    Args:
        start_time (datetime): Start time for fetching notifications
        end_time (datetime): End time for fetching notifications

    Returns:
        pd.DataFrame: DataFrame with notification data including job info
    """
    # Collect notification data across all time windows
    print("Collecting notifications data...")
    df = collect_notifications_data(start_time, end_time)

    # Use the parallel function to fetch job info
    print("Getting jobs info...")
    df_results = fetch_job_info_parallel(df, max_workers=10)

    # Merge back with original DataFrame
    return pd.concat([df.reset_index(drop=True), df_results.reset_index(drop=True)], axis=1)


def process_notifications_df(df_final):
    """Process the notifications DataFrame to identify True Positives and False Positives.

    Args:
        df_final (pd.DataFrame): The DataFrame returned by fetch_notifications

    Returns:
        pd.DataFrame: Processed DataFrame with TPs and FPs labeled and metrics calculated
    """
    df_sorted = df_final.sort_values(by=["job_name", "jobid", "job_attempt_index"]).reset_index(drop=True)

    # Shift flags to compare consecutive rows
    df_sorted["prev_LogSage recommendation"] = df_sorted["LogSage recommendation"].shift(1)
    df_sorted["prev_job_name"] = df_sorted["job_name"].shift(1)
    df_sorted["prev_LogSage explanation"] = df_sorted["LogSage explanation"].shift(1)

    # Filter for records where previous job exists, is from the same job_name, and previous recommendation was STOP
    df_with_prev = df_sorted[
        (df_sorted["prev_job_name"] == df_sorted["job_name"]) & (df_sorted["prev_LogSage recommendation"] == "STOP")
    ].copy()

    if len(df_with_prev) == 0:
        print("No STOP recommendations found")
        return pd.DataFrame()

    # Rename columns in a single operation
    df_with_prev = df_with_prev.rename(columns=COLUMN_RENAME_MAPPING)

    # Select the required columns
    df_output = df_with_prev[TP_FP_COLUMNS].copy()

    # Convert time strings to datetime objects
    df_output["slurm_start_time"] = pd.to_datetime(df_output["slurm_start_time"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
    df_output["slurm_end_time"] = pd.to_datetime(df_output["slurm_end_time"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)

    # Compute duration in hours
    df_output["elapsed_time_hours"] = (
        df_output["slurm_end_time"] - df_output["slurm_start_time"]
    ).dt.total_seconds() / 3600

    # Compute GPU-hours
    df_output["total_gpu_hours"] = df_output["elapsed_time_hours"] * df_output["total_gpu_count"]

    # Add labels based on checkpoints
    # Since all records have prev_job_logsage_recommendation == "STOP"
    # TP if no checkpoints, FP if checkpoints exist
    df_output.loc[df_output["num_checkpoints"] == 0, "label"] = "STOP_TP"
    df_output.loc[df_output["num_checkpoints"] != 0, "label"] = "STOP_FP"

    # Calculate metrics for STOP recommendations
    stop_tps = len(df_output[df_output["label"] == "STOP_TP"])
    stop_fps = len(df_output[df_output["label"] == "STOP_FP"])

    print(f"Total records: {len(df_output)}")
    print(f"STOP TPs: {stop_tps}")
    print(f"STOP FPs: {stop_fps}")

    if stop_tps + stop_fps > 0:
        total_gpu_hours = df_output[df_output["label"] == "STOP_TP"]["total_gpu_hours"].sum()
        print(f"Total GPU-hours saved: {total_gpu_hours}")
        print(f"FP rate: {stop_fps / (stop_fps + stop_tps)}")

    return df_output.reset_index(drop=True)


def fetch_data(start_time, end_time, upload=True):
    df_final = fetch_notifications(start_time, end_time)
    print("df_final size: ", df_final.shape)

    if len(df_final) > 0:
        df_final.to_csv("logsage_post_notifications.csv", index=False)

        df_output = process_notifications_df(df_final)
        print("df_output size: ", df_output.shape)

        if len(df_output) > 0:
            df_output.to_csv("logsage_output.csv", index=False)
            if upload:
                index_data_to_es(df_output.to_dict(orient="records"))


def index_data_test():
    df_output = pd.read_csv("logsage_output.csv")
    index_data_to_es(df_output.to_dict(orient="records"))
    print("done!")


def fetch_data_in_intervals(start_date, end_date, interval_days=10, upload=True):
    """Fetch data for a date range by splitting it into intervals.

    Args:
        start_date (datetime): Start date of the range
        end_date (datetime): End date of the range
        interval_days (int): Number of days per interval (default: 10)
        upload (bool): Whether to upload data to ES (default: True)
    """

    def fetch_data_for_interval(interval_start, interval_end):
        """Inner function to fetch data for a single interval."""
        print(f"\nProcessing interval: {interval_start} to {interval_end}")
        fetch_data(interval_start, interval_end, upload=upload)

    current_start = start_date

    while current_start < end_date:
        # Calculate end of current interval
        interval_end = current_start + timedelta(days=interval_days)

        # Don't exceed the overall end date
        interval_end = min(interval_end, end_date)

        # Fetch data for this interval
        fetch_data_for_interval(current_start, interval_end)

        # Move to next interval
        current_start = interval_end

    print(f"\nCompleted processing all intervals from {start_date} to {end_date}")


def fetch_data_date_range():
    # Example usage of fetch_data_in_intervals
    start_time = datetime(2025, 7, 14, 0, 0)
    end_time = datetime(2025, 10, 13, 0, 0)
    fetch_data_in_intervals(start_time, end_time, interval_days=10, upload=True)


def process_notifications_test():
    df_final = pd.read_csv("logsage_post_notifications.csv")

    df_output = process_notifications_df(df_final)
    print("df_output size: ", df_output.shape)

    if len(df_output) > 0:
        df_output.to_csv("logsage_output.csv", index=False)


def main():
    now = datetime.utcnow()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start_time = midnight - timedelta(days=1)
    end_time = midnight
    fetch_data(start_time, end_time, upload=True)


if __name__ == "__main__":
    # fetch_data_date_range()
    main()
