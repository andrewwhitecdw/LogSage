# To create an image with this Dockerfile, use either a docker compose file referencing this,
# or the following command from the **parent directory** of this file:
# docker build -f ./workflow_controller/k8s-runai/Dockerfile --secret id=gitlab,src=<abs_path>/.gitlab_access_token -t workflow_controller .
# here .gitlab_access_token is a file containing "gitlab_access_token_name=gitlab_access_token" docker build
# requires the absolute path to this file.
FROM python:3.12-slim

# Install poetry and configure it with the gitlab access token
RUN pip install --no-cache-dir poetry && poetry config virtualenvs.create false

# Copy and install dependencies
WORKDIR /app/attribution_analyzer
COPY attribution_analyzer/pyproject.toml .
COPY attribution_analyzer/poetry.lock .
RUN poetry install --no-interaction --no-ansi -vvv --no-root
COPY attribution_analyzer/README.md .

# Copy source code
COPY attribution_analyzer/attribution_analyzer ./attribution_analyzer
RUN poetry install --no-interaction --no-ansi -vvv

ENTRYPOINT ["attribution-analyzer"]
CMD ["serve"]
