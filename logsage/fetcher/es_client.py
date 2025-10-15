import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# Convert to datetime object
import pandas as pd

# install nvdataflow with numpy==1.26.4
from nvdataflow import post

# https://confluence.nvidia.com/display/nvdataflow/NVDataFlow#NVDataFlow-DataFieldNamingRules

# You need to create index patterns to visualize the data in Kibana
# https://gpuwa.nvidia.com/kibana/s/poc/app/management/kibana/indexPatterns


# TODO: read project and the version from config file

ES_PROJECT = "sandbox-ohazai-logsage-v5"
LOGSAGE_VERSION = "0.1.0"


def convert_date(date_obj):
    if isinstance(date_obj, pd.Timestamp):
        return date_obj.strftime("%Y-%m-%dT%H:%M:%SZ")
    return datetime.strptime(date_obj, "%Y-%m-%d %H:%M:%S+00:00").strftime("%Y-%m-%dT%H:%M:%SZ")


def record_to_dict(record):
    job_name = str(record["job_name"])
    job_id = int(record["job_id"])
    job_attempt_index = int(record["job_attempt_index"])
    timestamp = round(datetime.utcnow().timestamp() * 1000)
    _id = f"{job_id}_{job_attempt_index}_{hash(job_name)}"
    slurm_start_time = convert_date(record["slurm_start_time"]) if pd.notna(record["slurm_start_time"]) else None
    slurm_end_time = convert_date(record["slurm_end_time"]) if pd.notna(record["slurm_end_time"]) else None

    return {
        "_id": _id,
        "ts_created": timestamp,
        "version": LOGSAGE_VERSION,
        "job_id": job_id,
        "job_attempt_index": job_attempt_index,
        "job_name": job_name,
        "cluster": str(record["cluster"]) if pd.notna(record["cluster"]) else None,
        "num_checkpoints": int(record["num_checkpoints"]) if pd.notna(record["num_checkpoints"]) else 0,
        "prev_job_logsage_recommendation": str(record["prev_job_logsage_recommendation"])
        if pd.notna(record["prev_job_logsage_recommendation"])
        else None,
        "logsage_recommendation": str(record["logsage_recommendation"])
        if pd.notna(record["logsage_recommendation"])
        else None,
        "prev_job_logsage_text": str(record["prev_job_logsage_text"])
        if pd.notna(record["prev_job_logsage_text"])
        else None,
        "logsage_text": str(record["logsage_text"]) if pd.notna(record["logsage_text"]) else None,
        "slurm_start_time": slurm_start_time,
        "slurm_end_time": slurm_end_time,
        "total_gpu_count": int(record["total_gpu_count"]) if pd.notna(record["total_gpu_count"]) else 0,
        "elapsed_time_hours": float(record["elapsed_time_hours"]) if pd.notna(record["elapsed_time_hours"]) else 0.0,
        "total_gpu_hours": float(record["total_gpu_hours"]) if pd.notna(record["total_gpu_hours"]) else 0.0,
        "label": str(record["label"]) if pd.notna(record["label"]) else None,
    }


def _post_single_record(record):
    """Process a single record and return success status."""
    thread_name = threading.current_thread().name
    data = record_to_dict(record)
    record_id = data["_id"]
    slurm_end_time = data["slurm_end_time"]
    if (
        slurm_end_time.startswith("2025-09-20")
        or slurm_end_time.startswith("2025-09-21")
        or slurm_end_time.startswith("2025-09-22")
        or slurm_end_time.startswith("2025-09-29")
    ):
        print(f"[{thread_name}] WARNING: skipping record {data['_id']} on slurm_end_time={slurm_end_time}")
        return False, record_id

    print(f"[{thread_name}] Started processing record {record_id}")
    start_time = datetime.utcnow()

    result = post(data=data, project=ES_PROJECT, verbose=True)

    end_time = datetime.utcnow()
    duration = (end_time - start_time).total_seconds()

    if result != 201:
        print(f"[{thread_name}] ERROR: {result} for record {record_id} (took {duration:.2f}s)")
        return False, record_id

    print(f"[{thread_name}] Successfully uploaded record {record_id} (took {duration:.2f}s)")
    return True, record_id


def index_data_to_es(records, max_workers=10):
    print("Uploading data to ES...")
    print("posting to project: ", ES_PROJECT)
    num_records = len(records)
    print(f"Uploading {num_records} records with {max_workers} workers")
    print("--------------------------------")

    overall_start = datetime.utcnow()
    count = 0
    errors = 0

    # Use ThreadPoolExecutor for parallel uploads
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all records for processing
        future_to_record = {executor.submit(_post_single_record, record): record for record in records}

        # Process completed futures
        for future in as_completed(future_to_record):
            success, record_id = future.result()
            if success:
                count += 1
            else:
                errors += 1

    # Original sequential implementation (kept for future use)
    # for record in records:
    #     data = record_to_dict(record)
    #     result = post(data=data, project=ES_PROJECT, verbose=True)  # Capture the result of the post
    #     if result != 201:
    #         print(f"ERROR: {result}")
    #         errors += 1
    #     else:
    #         print(f"Record {data['_id']} uploaded successfully")
    #         count += 1

    overall_end = datetime.utcnow()
    total_duration = (overall_end - overall_start).total_seconds()

    print("--------------------------------")
    print(f"Uploaded {count} records successfully, with {errors} errors")
    print(f"Total time: {total_duration:.2f}s ({total_duration / num_records:.2f}s per record average)")


def upload_data_from_df(df):
    return index_data_to_es(df.to_dict(orient="records"))


def index_data_test():
    job_id = 123456789
    job_attempt_index = 2
    job_name = "train_bert_model_v3"
    timestamp = round(datetime.utcnow().timestamp() * 1000)
    data = {
        "_id": f"{job_id}_{job_attempt_index}_{hash(job_name)}",
        "ts_created": timestamp,
        "job_id": job_id,
        "job_attempt_index": job_attempt_index,
        "job_name": job_name,
        "cluster": "gpu-cluster-west",
        "num_checkpoints": 0,
        "prev_job_logsage_recommendation": "STOP",
        "logsage_recommendation": "RESTART",
        "prev_job_logsage_text": "CUDA out of memory error detected. GPU memory exhausted at 95% utilization.",
        "logsage_text": "Model successfully loaded. Training resumed from checkpoint.",
        "slurm_start_time": "2025-07-20T14:30:00Z",
        "slurm_end_time": "2025-07-20T18:45:30Z",
        "total_gpu_count": 8,
        "elapsed_time_hours": 4.258333,
        "total_gpu_hours": 34.066667,
        "label": "STOP_TP",
    }
    print("Uploading data to ES...")
    result = post(data=data, project=ES_PROJECT, verbose=True)
    print(f"Post result: {result}")
    print("Data uploaded successfully")


if __name__ == "__main__":
    index_data_test()
