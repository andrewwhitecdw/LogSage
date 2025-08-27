#  Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
#  NVIDIA CORPORATION and its licensors retain all intellectual property
#  and proprietary rights in and to this software, related documentation
#  and any modifications thereto.  Any use, reproduction, disclosure or
#  distribution of this software and related documentation without an express
#  license agreement from NVIDIA CORPORATION is strictly prohibited.
import os

import click
import uvicorn
from prometheus_fastapi_instrumentator import Instrumentator

from attribution_analyzer.server import app


@click.group(context_settings={"show_default": True})
@click.pass_context
def cli(ctx: click.Context):
    # ensure that ctx.obj exists and is a dict (in case `cli()` is called directly for some reason
    ctx.ensure_object(dict)


@cli.command()
@click.option(
    "--host",
    default="0.0.0.0",
    type=str,
    help="Host IP to serve the API on",
    show_envvar=True,
)
@click.option(
    "--port",
    default=9123,
    type=int,
    help="Port to serve the API on",
    show_envvar=True,
)
@click.option(
    "--expose-metrics",
    is_flag=True,
    default=True,
    help="Expose Prometheus metrics",
    show_envvar=True,
)
@click.option(
    "--metrics-endpoint",
    default="/metrics",
    type=str,
    help="Endpoint for Prometheus metrics to be exposed on",
    show_envvar=True,
)
@click.option(
    "--max-job-age-days",
    default=7,
    type=int,
    help="Maximum age of a job in days, influencing the time window for log retrieval",
    show_envvar=True,
)
@click.option(
    "--loki-auth-token",
    default="",
    type=str,
    help="Loki authentication token",
    show_envvar=True,
)
@click.option(
    "--loki-url",
    default="https://otys-cs-logs.nvidia.com",
    type=str,
    help="URL of the Loki server to hit",
    show_envvar=True,
)
@click.option(
    "--nvidia-api-key",
    default="",
    type=str,
    help="NVIDIA auth token for https://build.nvidia.com",
    show_envvar=True,
)
@click.option(
    "--fastapi-root-path",
    default="",
    type=str,
    help="Subpath acting as the root of the fastapi webserver. see https://fastapi.tiangolo.com/advanced/behind-a-proxy/",
    show_envvar=True,
)
@click.pass_context
def serve(
    ctx: click.Context,
    host: str,
    port: int,
    expose_metrics: bool,
    metrics_endpoint: str,
    max_job_age_days: int,
    loki_auth_token: str,
    loki_url: str,
    nvidia_api_key: str,
    fastapi_root_path: str,
):
    os.environ["NVIDIA_API_KEY"] = nvidia_api_key
    os.environ["MAX_JOB_AGE_DAYS"] = str(max_job_age_days)
    os.environ["LOKI_AUTH_TOKEN"] = loki_auth_token
    os.environ["LOKI_URL"] = loki_url
    os.environ["FAST_API_ROOT_PATH"] = fastapi_root_path

    # expose metrics endpoint
    if expose_metrics:
        Instrumentator().instrument(app).expose(app, endpoint=metrics_endpoint)

    uvicorn_log_config = uvicorn.config.LOGGING_CONFIG
    uvicorn_log_config["loggers"]["uvicorn.access"]["level"] = "WARNING"
    uvicorn_log_config["disable_existing_loggers"] = False
    uvicorn.run(app, host=host, port=port, log_config=uvicorn_log_config)


def main():
    cli(
        max_content_width=150,
        auto_envvar_prefix="APS",
    )


if __name__ == "__main__":
    main()
