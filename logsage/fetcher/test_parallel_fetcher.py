#!/usr/bin/env python3
"""Test script for parallel job info fetching using logsage_post_notifications.csv

Usage:
    python test_parallel_fetcher.py

The test uses test_input.csv which contains only the input columns from
logsage_post_notifications.csv (279 rows total).

By default, tests with 50 rows. To test with all rows, modify test_size in main().
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

# Import the get_job_info function from logsage_fetcher
from logsage.fetcher.logsage_fetcher import get_job_info


def test_sequential_fetching(df):
    """Test the original sequential approach for comparison"""
    print("\n" + "=" * 50)
    print("Testing SEQUENTIAL fetching...")
    print("=" * 50)

    start_time = time.time()

    # Apply the function to each job_id (original approach)
    df_results = df.apply(lambda row: get_job_info(row["jobid"], row["job_attempt"]), axis=1)

    end_time = time.time()
    elapsed = end_time - start_time

    print(f"Sequential fetching completed in {elapsed:.2f} seconds")
    print(f"Average time per job: {elapsed / len(df):.3f} seconds")

    return df_results


def test_parallel_fetching(df, max_workers=10):
    """Test the new parallel approach"""
    print("\n" + "=" * 50)
    print(f"Testing PARALLEL fetching with {max_workers} workers...")
    print("=" * 50)

    start_time = time.time()
    num_jobs = len(df)
    print(f"Fetching info for {num_jobs} jobs")

    # Prepare list to store results
    results = []
    successful = 0
    failed = 0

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
                successful += 1
            except Exception as e:
                print(f"Error processing job at index {row_idx}: {e}")
                failed += 1
                # Create empty Series for failed jobs
                empty_result = pd.Series(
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
                results.append((row_idx, empty_result))

    # Sort results by original index to maintain order
    results.sort(key=lambda x: x[0])

    # Extract just the Series objects
    df_results = pd.DataFrame([result[1] for result in results])

    end_time = time.time()
    elapsed = end_time - start_time

    print(f"Parallel fetching completed in {elapsed:.2f} seconds")
    print(f"Average time per job: {elapsed / len(df):.3f} seconds")
    print(f"Successful: {successful}, Failed: {failed}")

    # Check for None/NA values in critical fields
    null_job_ids = df_results["job_id"].isna().sum()
    null_job_names = df_results["job_name"].isna().sum()
    print(f"Null job_ids: {null_job_ids}, Null job_names: {null_job_names}")

    # Show sample of results
    print("\nSample results (first 5 rows):")
    print(df_results[["job_id", "job_name", "cluster", "total_gpu_count"]].head())

    # Check if any job_name is actually populated
    print("\nUnique job names found:")
    unique_names = df_results["job_name"].dropna().unique()
    print(f"Total unique job names: {len(unique_names)}")
    if len(unique_names) > 0:
        print("First few job names:")
        for name in unique_names[:3]:
            print(f"  - {name[:80]}..." if len(name) > 80 else f"  - {name}")

    return df_results


def main():
    """Main test function"""
    # Load the CSV file
    csv_path = "logsage/fetcher/test_input.csv"
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Verify the input doesn't already contain the data we're supposed to fetch
    api_columns = [
        "job_id",
        "job_name",
        "cluster",
        "num_checkpoints",
        "allocated_nodes",
        "start_time",
        "end_time",
        "total_gpu_count",
    ]
    existing_api_cols = [col for col in api_columns if col in df.columns]
    if existing_api_cols:
        print(f"WARNING: Input CSV already contains API columns: {existing_api_cols}")
        print("This test may not properly validate the API calls!")
    else:
        print("✓ Input CSV is clean - does not contain API result columns")

    # Take a subset for testing (adjust as needed)
    test_size = min(50, len(df))  # Test with first 50 rows or all if less
    # Uncomment to test with all rows:
    # test_size = len(df)

    df_test = df.head(test_size).copy()

    print(f"Total available jobs: {len(df)}")
    print(f"Testing with {len(df_test)} jobs")

    # Test with different numbers of workers
    worker_counts = [1, 5, 10, 20]

    # Store results for comparison
    results = {}

    # Test sequential (uncomment if you want to compare with sequential)
    # Note: This might take a while if the API is slow
    # results['sequential'] = test_sequential_fetching(df_test)

    # Test parallel with different worker counts
    for workers in worker_counts:
        results[f"parallel_{workers}"] = test_parallel_fetching(df_test, max_workers=workers)

    # Verify all results are the same (data integrity check)
    print("\n" + "=" * 50)
    print("Verifying data integrity...")
    print("=" * 50)

    # Compare first parallel result with others
    if len(results) > 1:
        base_key = next(iter(results.keys()))
        base_result = results[base_key]

        for key, result in results.items():
            if key != base_key:
                # Compare all values including NA
                matching = base_result.equals(result)
                print(f"{base_key} vs {key}: {'MATCH' if matching else 'MISMATCH'}")

    print("\nTest completed!")

    # Optionally save results for inspection
    # df_final = pd.concat([df_test, results['parallel_10']], axis=1)
    # df_final.to_csv('test_results.csv', index=False)
    # print(f"Results saved to test_results.csv")


if __name__ == "__main__":
    main()
