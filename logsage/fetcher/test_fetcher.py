from datetime import datetime

import requests
from nvdataflow import post

data = {
    "s_cluster": "logsage-test-cluster",  # "s_cluster" is also required field, we can start with cw-dfw-cs-001 for now
    "s_user": "logsage",
    "s_bad_nodes": "test, bad_nodes",
    "s_severity": "test, severity",
    "s_symptoms": "test, symptoms",
    "s_jobid": "1234567890",
    "ts_current_time": round(datetime.now().timestamp() * 1000),
}


def check_job_ep():
    print("\n---> Checking job endpoint")
    url_job = "http://job-manager:8080/job_status/805383"
    response = requests.get(url_job)
    response.raise_for_status()
    job = response.json()
    print(f"retrieved job: {job['job_name']}")
    return job


def check_notifications_ep():
    print("\n---> Checking notifications endpoint")
    url_nf = "http://warthog-notifications:8080/notifications"
    params = {"created_after": "2025-08-10T00:00:00Z", "created_before": "2025-08-10T01:00:00Z", "limit": 10}
    response = requests.get(url_nf, params=params)
    response.raise_for_status()
    notifications = response.json()
    print(notifications["items"][0]["message"].strip())
    return notifications


def check_es():
    print("\n---> Checking ES")
    result = post(data=data, project="df-sandbox-ohazai-logsage-test1")
    print(f"ES result: {result}")


if __name__ == "__main__":
    # check_job_ep()
    # check_notifications_ep()
    check_es()
