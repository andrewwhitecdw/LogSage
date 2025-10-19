#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Simple script to run the LogSage FastAPI server locally."""

import os
import sys

# Set debug mode IMMEDIATELY at module level, before any other imports
if "DEBUG" not in os.environ:
    os.environ["DEBUG"] = "true"


def main():
    """Run the FastAPI server."""
    print("🚀 Starting LogSage FastAPI Server...")
    print("📚 API Documentation: http://localhost:8000/docs")
    print("🛑 Press Ctrl+C to stop")
    print("-" * 40)

    try:
        import uvicorn

        uvicorn.run("logsage.auto_resume_policy.server:app", host="0.0.0.0", port=8000, reload=True)
    except KeyboardInterrupt:
        print("\n🛑 Server stopped")
    except ImportError:
        print("❌ Missing dependencies. Run: poetry install")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Server failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
