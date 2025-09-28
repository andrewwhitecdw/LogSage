#!/usr/bin/env python3
"""Simple script to run the LogSage FastAPI server locally.
"""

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
        uvicorn.run(
            "logsage.auto_resume_policy.server:app",
            host="0.0.0.0",
            port=8000,
            reload=True
        )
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
