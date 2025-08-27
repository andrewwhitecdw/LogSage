# Parse command line arguments
import time

from attribution_classes import ApplicationData
from error_attribution import *
from error_extraction import *

nv_pk = ""

os.environ["NVIDIA_API_KEY"] = nv_pk


def analyze_job(filename):

    log_path = filename+".log"

    print("log_path: ", log_path)

    with open(log_path, encoding='latin-1') as f:
        tm_text = f.readlines()

    s_time = time.time()

    attribution_output = {}
    attribution_output['attribution'] = {}
    corr_syslogs_errors_list = []
    app_time = time.time()
    app_data = ApplicationData()
    app_data = return_application_errors(tm_text, filename)
    print("App Time: ",time.time()-app_time)

    print("---------------App Errors:------------------")
    for error_app in app_data.application_errors_list_unique:
        print(error_app)
    print("--------------------------------------------")
    import numpy as np
    print("---------------App Errors Locations:------------------")
    errors_template = [error[1] for error in app_data.application_errors_list_full]
    errors_template = pd.unique(errors_template)
    for error_template in errors_template:
        errors_per_template= [error for error in app_data.application_errors_list_full if error_template == error[1]]
        print(errors_per_template[0][0])
        print("MIN: ",np.min([error[2] for error in errors_per_template]),"MAX: ",np.max([error[2] for error in errors_per_template])," / ",len(tm_text))
    print("--------------------------------------------")

    if len(app_data.application_errors_list_full)==0:
        print("Errors from application not found!")
        return [], "", "", "", "Not errors found"
    else:
        sol_time = time.time()

        solution_cat_proposed, training_started, error_category = get_proposed_solution_cat(app_data.application_errors_list_full,
                                                              [], tm_text, app_data.tm_text_unique, app_data.application_errors_list_iteration, app_data.traceback_dict)

        print("Sol Time: ", time.time() - sol_time)
        print()

        return app_data.application_errors_list_unique, solution_cat_proposed, training_started, error_category, app_data.finished

import os

log_files = [f[:-4] for f in os.listdir(".") if f.endswith(".log")]
log_files = ["/Users/helisha/Documents/nvidia_projects/fact-plugin/application_logs/"+f[:-4] for f in os.listdir("/Users/helisha/Documents/nvidia_projects/fact-plugin/application_logs") if f.endswith(".log") and 'server' not in f and 'sandbox' not in f and 'slurm-' not in f]

print(log_files)
print(len(log_files))

import random
# Set the seed for reproducibility
random.seed(42)

def get_files_after_target(files, target):
    if target in files:
        index = files.index(target)
        return files[index + 1:]
    return []

last_file = "gpt3-843m-1t-e4m2-fp32scalesnew-clamp-b16_4150_date_24-10-06_time_10-54-47"
last_file = "/Users/helisha/Documents/nvidia_projects/fact-plugin/application_logs/40N_cosmos_reasoning_holoAssist_caption_annotation2_p2-231821"
last_flag = False

log_files = files_after_target = get_files_after_target(log_files, last_file)

for file_log in log_files:

    if 'vlm' in file_log:
        continue

    while True:
        #try:

            random.seed(42)

            log_path = file_log + ".log"
            #if log_path == 'log-coreai_dlalgo_llm-llm.llama3-8b_1206161_0.log':
            #    break
            #if last_file in log_path:
            #    last_flag = True

            #if last_flag==False:
            #    continue

            with open(log_path, encoding='latin-1') as f:
                tm_text = f.read()

            if 'cosmos' in tm_text.lower() and 'raylet' not in tm_text.lower(): #'port error' in tm_text: #
                print("")
            else:
                break

            start_time = time.time()
            application_errors_list_unique, solution_cat_proposed, training_started, error_category, finished = analyze_job(file_log)
            if len(application_errors_list_unique) == 0:
                break
            unique_application_errors = []
            filenames = []
            log_sage_policy = []
            log_sage_cat = []
            log_sage_training_alert = []
            log_sage_runtime = []
            log_sage_finished = []
            filenames.append(file_log)
            log_sage_finished.append(finished)
            unique_application_errors.append("\n".join(application_errors_list_unique))
            # if len(solution_cat_proposed)==3:
            log_sage_policy.append(solution_cat_proposed)
            log_sage_cat.append(error_category)
            log_sage_training_alert.append(training_started)
            # else:
            #    log_sage_policy.append("")
            #    log_sage_cat.append("")
            #    log_sage_training_alert.append("")
            if 'yes -' in finished:
                filename = "AUTO_RESUME_FINISHED_SUCC.csv"
            else:
                filename = "AUTO_RESUME_FINISHED_ERR.csv"

            import pandas as pd

            # Write with the header
            # analyze_job("llmservice_nlp_fm_wiki_2024_py_562145_date_24-10-06_time_00-06-48") # Need to fix
            # analyze_job("n32-7b-sh2-actfix_189471_date_25-01-15_time_14-42-52")
            print("Total Time: ", time.time() - start_time)
            log_sage_runtime.append(time.time() - start_time)

            # Create the DataFrame
            df = pd.DataFrame({
                "filename": filenames,
                "app errors unique": unique_application_errors,
                "training_alert": log_sage_training_alert,
                "policy": log_sage_policy,
                "category": log_sage_cat,
                "finished": log_sage_finished,
                "runtime": log_sage_runtime
            })

            if os.path.exists(filename):
                df.to_csv(filename, mode="a", index=False, header=False)  # Append without the header
            else:
                df.to_csv(filename, mode="w", index=False, header=True)

            break