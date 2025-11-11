import os

# App configuration
class Config:
    # TODO: are we using these env variables at all?
    ATTRIBUTION = os.environ.get("LOGSAGE_ATTRIBUTION", "true").lower() == "true"
    VERBOSE = os.environ.get("LOGSAGE_VERBOSE", "true").lower() == "true"
    ISOLATION = os.environ.get("LOGSAGE_ISOLATION", "true").lower() == "true"
    NVIDIA_API_KEY: str = os.environ.get("NVIDIA_API_KEY", "")
    MODEL_NAME: str = os.environ.get("MODEL_NAME", "")
    MODEL_FUNCTION_ID: str = os.environ.get("MODEL_FUNCTION_ID", "")

    @classmethod
    def validate(cls):
        """Validate critical configuration fields."""
        if not cls.NVIDIA_API_KEY:
            raise ValueError("NVIDIA_API_KEY environment variable is required but not set")

