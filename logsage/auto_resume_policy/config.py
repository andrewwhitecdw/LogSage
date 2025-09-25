#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.


from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with validation and multiple configuration sources."""

    # Model configuration
    model_config = SettingsConfigDict(
        env_file=".env",  # Load from .env file
        env_file_encoding="utf-8",
        case_sensitive=False,  # Environment variables are case-insensitive
        extra="ignore",  # Ignore extra fields
        env_prefix="LOGSAGE_",  # Optional: add prefix to all env vars
    )

    # Configuration fields
    max_job_age_days: int = Field(
        default=7,
        ge=1,
        le=30,
        description="Maximum age of jobs to fetch (in days)",
        env="MAX_JOB_AGE_DAYS",  # Override prefix for this field
    )

    loki_auth_token: str = Field(
        default="",
        description="Authentication token for Loki",
        env="LOKI_AUTH_TOKEN",
    )

    loki_url: str = Field(
        default="https://otys-cs-logs.nvidia.com",
        description="Loki server URL",
        env="LOKI_URL",
    )

    fast_api_root_path: str = Field(
        default="",
        description="Root path for FastAPI application",
        env="FAST_API_ROOT_PATH",
    )

    debug: bool = Field(
        default=False,
        description="Enable debug mode",
        env="DEBUG",
    )

    nvidia_api_key: str = Field(
        default="",
        description="NVIDIA API key for AI endpoints",
        env="NVIDIA_API_KEY",
    )

    # Cluster mapping - using a property for complex types
    cluster_name_id_map: dict[str, str] = Field(
        default_factory=lambda: {
            "cw-dfw": "draco-cw-DFW",
            "cw-pdx": "draco-cw-PDX",
            "aws-iad": "draco-aws-IAD",
        },
        description="Mapping of cluster names to IDs",
    )

    # Optional: Custom validation
    @field_validator("nvidia_api_key")
    @classmethod
    def validate_api_key(cls, v: str) -> str:
        """Validate API key format if provided."""
        if v and not v.startswith(("nvapi-", "Bearer")):
            # Just a warning, not an error
            print(f"Warning: NVIDIA_API_KEY format might be incorrect: {v[:10]}...")
        return v

    @field_validator("loki_url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        """Ensure URL has proper format."""
        if v and not v.startswith(("http://", "https://")):
            raise ValueError("Loki URL must start with http:// or https://")
        return v.rstrip("/")  # Remove trailing slash

    # Helper methods
    def get_cluster_id(self, cluster_name: str) -> str | None:
        """Get cluster ID from name."""
        return self.cluster_name_id_map.get(cluster_name)

    def is_production(self) -> bool:
        """Check if running in production mode."""
        return not self.debug

    def require_auth_tokens(self) -> None:
        """Validate that required auth tokens are present."""
        if not self.nvidia_api_key:
            raise ValueError("NVIDIA_API_KEY is required")
        if not self.loki_auth_token:
            raise ValueError("LOKI_AUTH_TOKEN is required")


# Usage examples in comments:
"""
# 1. From environment variables (default)
export LOGSAGE_MAX_JOB_AGE_DAYS=14
export LOGSAGE_DEBUG=true
settings = Settings()

# 2. From .env file
# Create .env file:
# LOGSAGE_MAX_JOB_AGE_DAYS=14
# LOGSAGE_DEBUG=true
settings = Settings()

# 3. From explicit values
settings = Settings(
    max_job_age_days=14,
    debug=True,
    nvidia_api_key="nvapi-xxx" #pragma: allowlist secret
)

# 4. From JSON file
import json
with open("config.json") as f:
    settings = Settings(**json.load(f))

# 5. From YAML file
import yaml
with open("config.yaml") as f:
    settings = Settings(**yaml.safe_load(f))

# 6. From multiple sources (priority order: explicit > env > .env > defaults)
settings = Settings(
    _env_file="production.env",
    debug=True  # This overrides the .env file
)
"""
