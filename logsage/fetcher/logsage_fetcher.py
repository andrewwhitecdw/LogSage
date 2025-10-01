import re
from datetime import datetime, timedelta

import pandas as pd
import requests
from es_client import index_data_to_es

# TODO: read the following from config file:
# - url_nf (default: "http://warthog-notifications:8080/notifications")
# - url_job (default: "http://job-manager:8080/job_status/{job_id}?job_attempt_index={job_attempt}")
# - project (default: "sandbox-ohazai-logsage-test2")
# - version (default: "0.1.0")
# - upload flag (default: True)
# - output file names (default: "logsage_post_notifications.csv" and "logsage_output.csv")


# Set the API endpoint
url_nf = "http://localhost:8082/notifications"
# url_nf = "http://warthog-notifications:8080/notifications"


# Function to query the API and extract the fields
def get_job_info(job_id, job_attempt):
    url = f"http://localhost:8081/job_status/{job_id}?job_attempt_index={job_attempt}"
    # url = f"http://job-manager:8080/job_status/{job_id}?job_attempt_index={job_attempt}"
    try:
        response = requests.get(url)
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

    except requests.RequestException:
        # Handle errors or timeouts
        return pd.Series(
            {
                "job_id": None,
                "job_attempt_index": None,
                "job_name": None,
                "cluster": None,
                "num_checkpoints": 0,
                "allocated_nodes": None,
                "start_time": "",
                "end_time": "",
                "total_gpu_count": 0,
            }
        )


def fetch_notifications(start_time, end_time):
    """Fetch notifications from the API between start_time and end_time in hourly windows.

    Args:
        start_time (datetime): Start time for fetching notifications
        end_time (datetime): End time for fetching notifications

    Returns:
        pd.DataFrame: DataFrame with notification data including job info
    """
    delta = timedelta(hours=1)
    current_time = start_time
    count = 0

    list_jobid = []
    list_policy = []
    list_explanation = []
    list_attempt = []

    LIMIT = 1000
    count = 0

    while current_time < end_time:
        created_after = current_time.isoformat() + "Z"
        created_before = (current_time + delta).isoformat() + "Z"
        print("fetching from", created_after, "to", created_before)

        # Query parameters for 1-hour window
        params = {"created_after": created_after, "created_before": created_before, "limit": LIMIT}

        try:
            response = requests.get(url_nf, params=params)
            response.raise_for_status()

            notifications = response.json()

            if len(notifications["items"]) == LIMIT:
                print("Limit exceeded")

            n_notifications = len(notifications["items"])
            print("fetched:", n_notifications, "notifications")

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

            # print(f"\nTime window {created_after} to {created_before}: Retrieved {len(notifications)} notifications")

        except requests.exceptions.RequestException as e:
            print(f"Request failed for window {created_after} to {created_before}: {e}")

        current_time += delta

    # Create the DataFrame
    df = pd.DataFrame(
        {
            "jobid": list_jobid,
            "job_attempt": list_attempt,
            "LogSage recommendation": list_policy,
            "LogSage explanation": list_explanation,
        }
    )

    recommendation_mapping = {
        "RESTART IMMEDIATE": "RESTART",
        "STOP - DONT RESTART IMMEDIATE": "STOP",
        "Errors not found": "ERRORS NOT FOUND",
        "Shuffling ambiguous nodes:": "TEMPORAL ISOLATION",
    }
    df["LogSage recommendation"] = df["LogSage recommendation"].map(recommendation_mapping)

    print("Getting jobs info...")
    # Apply the function to each job_id
    df_results = df.apply(lambda row: get_job_info(row["jobid"], row["job_attempt"]), axis=1)

    # Merge back with original DataFrame
    df_final = pd.concat([df, df_results], axis=1)

    return df_final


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

    # Condition: current and previous both match condition and are from the same jobname
    df_sorted_STOP = df_sorted[
        (df_sorted["prev_LogSage recommendation"] == "STOP") & (df_sorted["job_name"] == df_sorted["prev_job_name"])
    ]

    if len(df_sorted_STOP) == 0:
        print("No STOP recommendations found")
        return pd.DataFrame()

    df_sorted_STOP = df_sorted_STOP.rename(columns={"LogSage recommendation": "logsage_recommendation"})
    df_sorted_STOP = df_sorted_STOP.rename(columns={"prev_LogSage recommendation": "prev_job_logsage_recommendation"})
    df_sorted_STOP = df_sorted_STOP.rename(columns={"LogSage explanation": "logsage_text"})
    df_sorted_STOP = df_sorted_STOP.rename(columns={"prev_LogSage explanation": "prev_job_logsage_text"})
    df_sorted_STOP = df_sorted_STOP.rename(columns={"start_time": "slurm_start_time"})
    df_sorted_STOP = df_sorted_STOP.rename(columns={"end_time": "slurm_end_time"})

    TPs = df_sorted_STOP[df_sorted_STOP["num_checkpoints"] == 0][
        [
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
    ]
    FPs = df_sorted_STOP[df_sorted_STOP["num_checkpoints"] != 0][
        [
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
    ]
    print("TPs size: ", TPs.shape)
    print("FPs size: ", FPs.shape)

    # Convert time strings to datetime objects
    TPs["slurm_start_time"] = pd.to_datetime(TPs["slurm_start_time"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
    TPs["slurm_end_time"] = pd.to_datetime(TPs["slurm_end_time"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
    FPs["slurm_start_time"] = pd.to_datetime(FPs["slurm_start_time"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
    FPs["slurm_end_time"] = pd.to_datetime(FPs["slurm_end_time"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)

    # Compute duration in hours
    TPs["elapsed_time_hours"] = (TPs["slurm_end_time"] - TPs["slurm_start_time"]).dt.total_seconds() / 3600
    FPs["elapsed_time_hours"] = (FPs["slurm_end_time"] - FPs["slurm_start_time"]).dt.total_seconds() / 3600

    # Compute GPU-hours
    TPs["total_gpu_hours"] = TPs["elapsed_time_hours"] * TPs["total_gpu_count"]
    FPs["total_gpu_hours"] = FPs["elapsed_time_hours"] * FPs["total_gpu_count"]

    total_gpu_hours = TPs["total_gpu_hours"].sum()
    print(f"Total GPU-hours saved: {total_gpu_hours}")
    print(f"FP rate: {len(FPs) / (len(FPs) + len(TPs))}")

    TPs["label"] = "STOP_TP"
    FPs["label"] = "STOP_FP"

    df_output = pd.concat([TPs, FPs], axis=0).reset_index(drop=True)

    return df_output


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


def main():
    now = datetime.utcnow()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start_time = midnight - timedelta(days=1)
    end_time = midnight
    fetch_data(start_time, end_time, upload=True)


def index_data_test():
    df_output = pd.read_csv("logsage_output.csv")
    index_data_to_es(df_output.to_dict(orient="records"))
    print("done!")


def fetch_data_test():
    start_time = datetime(2025, 8, 15, 0, 0)
    end_time = datetime(2025, 8, 25, 12, 0)
    fetch_data(start_time, end_time, upload=False)


if __name__ == "__main__":
    index_data_test()
