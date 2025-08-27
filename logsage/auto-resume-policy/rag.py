import functools
import hashlib
import os
import json
from pathlib import Path

# Create a cache directory if it doesn't exist
CACHE_DIR = Path(os.path.expanduser("~/.cache/auto-resume-policy"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def cache_to_disk(func):
    """Cache function results to disk based on input parameters hash"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Cache key based on function name and arguments
        key_parts = [func.__name__]
        key_parts.extend([str(arg) for arg in args])
        key_parts.extend([f"{k}={v}" for k, v in sorted(kwargs.items())])
        key = "_".join(key_parts)
        
        # Hash of the key for the filename
        hashed_key = hashlib.md5(key.encode()).hexdigest()
        cache_file = CACHE_DIR / f"{hashed_key}.json"
        
        # Check if result is already cached
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error reading cache: {e}")
        
        # If not cached or error reading cache, call the original function
        result = func(*args, **kwargs)
        
        # Cache the result
        try:
            with open(cache_file, 'w') as f:
                json.dump(result, f)
        except Exception as e:
            print(f"Error writing to cache: {e}")
            
        return result
    return wrapper

NVIDIA_ACTIONS = {}
NVIDIA_ACTIONS['xid-13'] = """
Run DCGM and Field diagnostics to confirm if the issue is related to hardware. If not, debug the user application using guidance fromhttps://docs.nvidia.com/deploy/xid-errors/index.html.
If the latter, see Report a GPU Issue.

Ensure the latest driver is installed and follow the following steps for debug and triage:
User Application Fault:
This event is logged for general user application faults.
Run the application in cuda-gdb or the Compute Sanitizer “memcheck” tool.
Run the application with CUDA_DEVICE_WAITS_ON_EXCEPTION=1 and attach later with cuda-gdb.
Hardware Error:
Run DCGM and Field Diagnostics to confirm if the issue is related to hardware.
If not, debug this error using the following user application fault guidance.
"""

NVIDIA_ACTIONS['xid-31'] = """
Debug the user application unless the issue is new and there have been no changes to the application but there has been changes to GPU driver or other GPU system software.
If the latter, see Report a GPU Issue.

Ensure the latest driver is installed and follow the following steps for debug and triage:
User Application Fault:
This event is logged for general user application faults.
Run the application in cuda-gdb or the Compute Sanitizer “memcheck” tool.
Run the application with CUDA_DEVICE_WAITS_ON_EXCEPTION=1 and attach later with cuda-gdb.
Hardware:
Run DCGM and Field Diagnostics to confirm if the issue is related to hardware.
If not, debug this error using the following user application fault guidance.
"""

NVIDIA_ACTIONS['xid-38'] = """
REPORT_ISSUE
"""

NVIDIA_ACTIONS['xid-48'] = """
If Xid 48 is followed by Xid 63 or 64: Drain/cordon the node, wait for all work to complete, and reset GPU(s) reporting the XID (refer to GPU reset capabilities/limitations section below).
If Xid 48 is not followed by Xid 63 or 64: running field diagnostics to collect additional debug information for further analysis.
See below for guidelines on when to RMA GPUs based on excessive errors.

If Xid 48 (Double Bit ECC) is followed by Xid 63 (Row-remapping recording event) or Xid 64 (Row-remapping recording failure):
Drain and cordon the node, wait for all work to complete.
Reset GPUs reporting the XID to recover.
Refer to the GPU reset capabilities and limitation section.
If Xid 48 (Double Bit ECC) is not followed by Xid 63 (Row-remapping recording event) or Xid 64 (Row-remapping recording failure):
Run Field Diagnostics to collect additional information.
"""

NVIDIA_ACTIONS['xid-61'] = """
Report a GPU Issue and Reset GPU(s) reporting the XID (refer GPU reset capabilities/limitations section below).
Follow the instructions on “Report a GPU Issue” at https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html#reporting-gpu-issue.
"""

NVIDIA_ACTIONS['xid-62'] = """
Report a GPU Issue and Reset GPU(s) reporting the XID (refer GPU reset capabilities/limitations section below).

When one of the XID 62 / 119 / 120 is observed, partners are advised to run DCGM-EUD:
dcgmi diag -r 4
If EUD passes, partner can return the system to production. Partners must reload the driver to recover the system.
Details on DCGM EUD can be found at: https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-eud.html
If EUD fails, partners must run the Field Diagnostics tool and file a NVBug.
Follow the instructions on "Report a GPU Issue" at https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html#reporting-gpu-issue..
"""

NVIDIA_ACTIONS['xid-63'] = """
If associated with XID 48, drain/cordon the node, wait for all work to complete, and reset GPU(s) reporting the XID (refer GPU reset capabilities/limitations section below).
If not, it is from a single bit error and the system can keep running as is until there is a convenient time to reboot it.
See below for guidelines on when to RMA GPUs based on excessive errors.
"""

NVIDIA_ACTIONS['xid-64'] = """
If associated with XID 48, drain/cordon the node, wait for all work to complete, and reset GPU(s) reporting the XID (refer GPU reset capabilities/limitations section below), however the node should be monitored closely. 
If there is no associated XID 48 error, then these are related to single bit-errors. The GPU(s) reporting the error must be reset (refer to GPU reset capabilities/limitations section below) immediately since there is a recording failure. If the errors continue, drain, triage, and see Report a GPU Issue.
See below for guidelines on when to RMA GPUs based on excessive errors.
"""

NVIDIA_ACTIONS['xid-74'] = """
Extract the hex strings from the XID error message. eg: (0x12345678, 0x12345678, 0x12345678, 0x12345678, 0x12345678, 0x12345678, 0x12345678) Look at the bolded DWORD (the first) and take the following paths if the particular bits (counting from LSB side) are set.
Bits 4 or 5: Likely HW issue with ECC/Parity --> If seen more than 2 times on the same link, report a bug.
Bits 21 or 22: Marginal channel SI issue. Check link mechanical connections. If other errors accompany, follow the resolution for those.
Bits 8, 9, 12, 16, 17, 24, 28: Could possibly be a HW issue: Check link mechanical connections and re-seat if a field resolution is required. Run diags if issue persists.
"""

NVIDIA_ACTIONS['xid-79'] = """
Drain and see Report a GPU Issue.
"""

NVIDIA_ACTIONS['xid-92'] = """
See Running Field Diagnostics to collect additional debug information.
See below for guidelines on when to RMA GPUs based on excessive errors.

Run Field Diagnostics to collect additional debug information.
"""

NVIDIA_ACTIONS['xid-94'] = """
The application that encountered the error needs to be restarted. All other applications on the system can keep running as is until there is a convenient time to reset the GPU (refer to GPU reset capabilities/limitations section below) or reboot for row remapping to activate.
See below for guidelines on when to RMA GPUs based on row remapping failures

The application that encountered this error must be restarted.
All other applications on the system can keep running as is until there is a convenient time to reset the GPUs.
"""

NVIDIA_ACTIONS['xid-95'] = """
The node should be rebooted immediately since there is an uncorrectable uncontained ECC error. If the errors continue, drain, triage, and see Report a GPU Issue.
See below for guidelines on when to RMA GPUs based on row remapping failures.

GPU should be reset immediately since there is an uncorrectable uncontained ECC error.
"""

NVIDIA_ACTIONS['xid-109'] = """
Follow the instructions on "Report a GPU Issue" at https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html#reporting-gpu-issue.
"""

NVIDIA_ACTIONS['xid-119'] = """
One or both of these events may be logged when an error occurs in code running on the GSP core of the GPU and/or a timeout occurs while waiting for the GSP core of the GPU to respond to an RPC message. A GPU reset or node power cycle may be needed if the error persists. If this problem reoccurs after a power cycle, follow the NVIDIA GPU Debug Guidelines document for additional debugging steps: https://docs.nvidia.com/deploy/gpu-debug-
https://docs.nvidia.com/deploy/xid-errors/index.html#topic_5_13guidelines/index.html

Follow the instructions on "Report a GPU Issue" at https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html#reporting-gpu-issue.
"""

NVIDIA_ACTIONS['xid-120'] = """
One or both of these events may be logged when an error occurs in code running on the GSP core of the GPU and/or a timeout occurs while waiting for the GSP core of the GPU to respond to an RPC message. A GPU reset or node power cycle may be needed if the error persists. If this problem reoccurs after a power cycle, follow the NVIDIA GPU Debug Guidelines document for additional debugging steps: https://docs.nvidia.com/deploy/gpu-debug-
https://docs.nvidia.com/deploy/xid-errors/index.html#topic_5_13guidelines/index.html

Follow the instructions on "Report a GPU Issue" at https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html#reporting-gpu-issue.
"""

NVIDIA_ACTIONS['xid-121'] = """
This event may occur when the GPU driver has observed corrected errors on the C2C NVLink connection to a Grace CPU. These errors are corrected by the system and have no operational impact. Resetting the GPU at an available service window will allow the GPU to retrain the link.
"""

NVIDIA_ACTIONS['xid-123'] = """
Report a GPU issue and reset GPU(s) reporting the XID (refer to GPU reset capabilities/limitations section provided in Section D.9 of the FM User Guide: https://docs.nvidia.com/datacenter/tesla/pdf/fabric-manager-user-guide.pdf).

Follow the instructions on "Report a GPU Issue" at https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html#reporting-gpu-issue.
"""

NVIDIA_ACTIONS['xid-137'] = """
This event is logged when a fault is reported by the remote MMU, such as when an illegal NVLink peer-to-peer access is made by an applicable unit on the chip. Typically these are application-level bugs, but can also be driver bugs or hardware bugs.
When this event is logged, NVIDIA recommends the following:
Run the application in cuda-gdb or Compute Sanitizer ""memcheck"" tool, or
Run the application with CUDA_DEVICE_WAITS_ON_EXCEPTION=1 and then attach later with cuda-gdb, or
Contact your hardware support representative if the previous two come back inconclusive to eliminate potential NVIDIA driver or hardware bug.
Note: The cuda-memcheck tool instruments the running application and reports which line of code performed the illegal read.
"""

NVIDIA_ACTIONS['xid-140'] = """
This event may occur when the GPU driver has observed uncorrectable errors in GPU memory, in such a way as to interrupt the GPU driver's ability to mark the pages for dynamic page offlining or row remapping. Reset the GPU, and if the problem persists, contact your hardware vendor for support.
https://docs.nvidia.com/deploy/xid-errors/index.html#topic_5_15

This error occurs when GPU has observed uncorrectable errors in GPU memory and the GPU driver is unable to perform dynamic blacklisting or row remapping.
Reset GPUs reporting the XID to recover.
If problem persists, follow the instructions on "Report a GPU Issue" at https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html#reporting-gpu-issue.
"""

NVIDIA_ACTIONS['xid-142'] = """
This error occurs when GPU has observed uncorrectable errors in GPU memory and the GPU driver is unable to perform dynamic blacklisting or row remapping.
Reset GPUs reporting the XID to recover.
If problem persists, follow the instructions on "Report a GPU Issue" at https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html#reporting-gpu-issue.
"""

NVIDIA_ACTIONS['xid-143'] = """
Run Field Diagnostics to collect additional information.
"""

NVIDIA_DESCRIPTION = {}
NVIDIA_DESCRIPTION['xid-13'] = """
GR: SW Notify Error: this event is logged for general user application faults. Typically this is an out-of-bounds error where the user has walked past the end of an array, but could also be an illegal instruction, illegal register, or other case.
In rare cases, it's possible for a hardware failure or system software bugs to materialize as XID 13.
"""

NVIDIA_DESCRIPTION['xid-31'] = """
FIFO: MMU Error: this event is logged when a fault is reported by the MMU, such as when an illegal address access is made by an applicable unit on the chip. Typically these are application-level bugs, but can also be driver bugs or hardware bugs.
"""

NVIDIA_DESCRIPTION['xid-38'] = """
Driver firmware error
"""

NVIDIA_DESCRIPTION['xid-48'] = """
DBE (Double Bit Error) ECC Error: this event is logged when the GPU detects that an uncorrectable error occurs on the GPU.
"""

NVIDIA_DESCRIPTION['xid-61'] = """
Internal micro-controller breakpoint/warning
"""

NVIDIA_DESCRIPTION['xid-62'] = """
Internal micro-controller halt
"""

NVIDIA_DESCRIPTION['xid-63'] = """
ECC Page Retirement: these events are logged when the GPU handles ECC memory errors on the GPU. GPU memory remapping event.
"""

NVIDIA_DESCRIPTION['xid-64'] = """
Row Remapping: these events are logged when the GPU handles ECC memory errors on the GPU. GPU memory remapping failure.
"""

NVIDIA_DESCRIPTION['xid-74'] = """
NVLink Error: This event is logged when the GPU detects that a problem with a connection from the GPU to another GPU or NVSwitch over NVLink. A GPU reset or node reboot is needed to clear this error. This event may indicate a hardware failure with the link itself, or may indicate a problem with the device at the remote end of the link. For example, if a GPU fails, another GPU connected to it over NVLink may report an Xid 74 simply because the link went down as a result.
"""

NVIDIA_DESCRIPTION['xid-79'] = """
GPU has fallen off the bus. This event is logged when the GPU driver attempts to access the GPU over its PCI Express connection and finds that the GPU is not accessible. This event is often caused by hardware failures on the PCI Express link causing the GPU to be inaccessible due to the link being brought down. Reviewing system event logs and kernel PCI event logs may provide additional indications of the source of the link failures. This event may also be cause by failing GPU hardware or other driver issues.
"""

NVIDIA_DESCRIPTION['xid-92'] = """
High single-bit ECC error rate.
"""

NVIDIA_DESCRIPTION['xid-94'] = """
Contained memory error: these events are logged when GPU drivers handle errors in GPUs that support error containment.
"""

NVIDIA_DESCRIPTION['xid-95'] = """
Uncontained memory error: These events are logged when GPU drivers handle errors in GPUs that support error containment.
"""

NVIDIA_DESCRIPTION['xid-109'] = """
Context Switch Timeout Error.
"""

NVIDIA_DESCRIPTION['xid-119'] = """
GSP RPC Timeout: these events may be logged when an error occurs in code running on the GSP core of the GPU and/or a timeout occurs while waiting for the GSP core of the GPU to respond to an RPC message.
"""

NVIDIA_DESCRIPTION['xid-120'] = """
GSP Error: these events may be logged when an error occurs in code running on the GSP core of the GPU and/or a timeout occurs while waiting for the GSP core of the GPU to respond to an RPC message.
"""

NVIDIA_DESCRIPTION['xid-121'] = """
C2C Link corrected error: This event may occur when the GPU driver has observed corrected errors on the C2C NVLink connection to a Grace CPU. These errors are corrected by the system and have no operational impact.
"""

NVIDIA_DESCRIPTION['xid-123'] = """
SPI PMU RPC Write Failure
"""

NVIDIA_DESCRIPTION['xid-137'] = """
NVLink FLA privilege error: this event is logged when a fault is reported by the remote MMU, such as when an illegal NVLink peer-to-peer access is made by an applicable unit on the chip. Typically these are application-level bugs, but can also be driver bugs or hardware bugs.
"""

NVIDIA_DESCRIPTION['xid-140'] = """
ECC unrecovered error: this event may occur when the GPU driver has observed uncorrectable errors in GPU memory, in such a way as to interrupt the GPU driver's ability to mark the pages for dynamic page offlining or row remapping.
"""

NVIDIA_DESCRIPTION['xid-142'] = """
This error occurs when GPU has observed uncorrectable errors in GPU memory and the GPU driver is unable to perform dynamic blacklisting or row remapping.
"""

NVIDIA_DESCRIPTION['xid-143'] = """
GPU init error
"""
