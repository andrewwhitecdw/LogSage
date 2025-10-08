
## Table of Contents

- [LogSage OSS Contribution Rules](#logsage-oss-contribution-rules)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Branch Naming](#branch-naming)
- [Pre-commit Hooks](#pre-commit-hooks)
- [Adding Dependencies](#adding-dependencies)
- [File Size](#file-size)
- [Running Tests](#running-tests)
- [CodeRabbit - AI Code Reviews](#coderabbit---ai-code-reviews)
- [VSCode Development Container (Optional)](#vscode-development-container-optional)
- [Updating License Information](#updating-license-information)
- [Versioning and Packaging](#versioning-and-packaging)

## LogSage OSS Contribution Rules

Thank you for your interest in contributing to this project. We value collaboration, clear ownership, and high standards of responsibility. These guidelines outline how to contribute effectively and responsibly, ensuring that code quality, project direction, and accountability are maintained. 

Please note that as a contributor, you are responsible for responding to feedback and ongoing maintenance of your contributions. By following these guidelines, you help maintain a high-quality, collaborative and productive environment for all contributors. Any code, comments, issues and other contributions violating these guidelines will be subject to removal.

## Prerequisites

- **Python**: Ensure you have Python version 3.9 or higher installed.
  - We recommend managing your Python versions with [pyenv](https://github.com/pyenv/pyenv) or [conda](https://docs.conda.io/en/latest/). 
  - For seamless management of both Python versions and virtual environments, consider using [pyenv-virtualenv](https://github.com/pyenv/pyenv-virtualenv), which can be combined with pyenv.
- **Poetry**: You must have [Poetry](https://python-poetry.org/docs) installed. If you don't have it, install it with:

  ```bash
  pipx install poetry
  ```
  
  Or follow the [official installation instructions](https://python-poetry.org/docs/#installation).
- **Docker**: Required for running integration tests and certain components.

## Installation

To install the necessary dependencies and set up the environment:

First create and *activate* virtual environment (using conda/venv/virtualenv), then run:

```bash
make install
```

This command will install Poetry, and install dependencies inside your virtual environment. It also sets up pre-commit hooks.

### Virtual environments
When working with Poetry and virtual environments, you have two main options:

#### 1. You create and activate a virtual environment yourself (recommended for most workflows)

- Activate your environment **before** running `make install` (or any `poetry` commands).
- Poetry will detect the active environment and install all dependencies into it.
- This is the best way to ensure all tools (like `pytest`, `pre-commit`, etc.) are available in your shell.

**Example Workflow**

Below is an example workflow for setting up your development environment and running tests:

a. Clone the repository
   ```bash
   git clone <repo-url>
   cd <project-directory>
   ```

b. Create and activate a virtual environment (using conda, venv, or pyenv):
   - Using `venv`:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   - Or using `conda`:
     ```bash
     conda create -n nais-dev python=3.9
     conda activate nais-dev
     ```

c. Install dependencies and set up pre-commit hooks:
   ```bash
   make install
   ```

This workflow ensures your environment is properly set up, dependencies are installed in the correct place.


#### 2. Let Poetry manage the virtual environment for you

- If no virtual environment is active, Poetry will automatically create and manage one for you.
- This project is configured with `virtualenvs.in-project = true`, so Poetry will create the virtual environment in the project directory as `.venv/`.
- To run commands in Poetry's managed environment, prefix them with `poetry run` (e.g., `poetry run pytest`).
- You can also activate Poetry's environment with `poetry shell`.

**Note**: With this approach, you'll need to use `poetry run` before commands like `pytest`, `pre-commit`, etc., or activate the *Poetry shell* first.


## Branch Naming

Branch are linked to JIRA project NAIS (Networking AI Security).

*Format Requirements:*
- Use dashes (`-`) to separate components.
- Branch name must match the regex pattern: `^(NAIS-(0|[1-9][0-9]*))-[a-z0-9\-]{2,30}$`

*Components:*
1. **Ticket number**: The branch must start with `NAIS-` followed by a number (e.g., `NAIS-123`). Use `NAIS-0` if there is no ticket.
2. **Descriptive name**: After the ticket number and a dash, use 2-30 characters consisting only of lowercase letters, numbers, and dashes (e.g., `add-unit-tests`).  
   - No uppercase letters, underscores, or special characters other than dash are allowed.

*Examples:*
- `NAIS-1234-add-authentication-logging`
- `NAIS-0-ohazai-test-reports`
- `NAIS-567-update-readme`

## Pre-commit Hooks

To ensure code quality and consistency, pre-commit hooks are used. 
Run the following command to execute all pre-commit hooks:

```bash
make hooks
```
This command will run all pre-commit checks on the codebase, helping to catch issues before they are committed.

If you only run a linter on your files:
```bash
make lint
```

And if you only lint statistics are needed:
```bash
make lint-stats
```

## Adding Dependencies

To add a new dependency to your project, use the following command:
  ```bash
  poetry add <dependecy_name> = "<version>"
  ```
When adding a dependency, always pin it to a specific version using Poetry's syntax.  
For example, to add version `1.2.3` of `requests`, run the following to pin to any version >= 1.2.3 but < 2.0.0:
  ```bash
  poetry add requests = "^1.2.3"
  ```

## File Size

Maximum file size allowed is 2MB, for keeping repo size small enough (Git remembers everything!)
### Large Files: Use Git LFS

For files over 2MB (e.g., models, datasets), use [Git LFS](https://git-lfs.com/):

1. **Install LFS** (once per machine):
   ```bash
   # Ubuntu: 
   sudo apt-get install git-lfs
   # Mac: 
   brew install git-lfs
   # Or: 
   git lfs install
   ```

2. **Track file types** (once per repo):
   ```bash
   git lfs track "*.bin"
   git add .gitattributes
   ```

3. **Add and commit files as usual**:
   ```bash
   git add large_file.bin
   git commit -m "Add large file with LFS"
   git push
   ```

**Note:** Never commit large files without LFS. All contributors must have Git LFS installed.



## Running Tests

To execute tests, use the following commands:

- **Basic Tests**:

  ```bash
  make test
  ```

  This will run all tests located in the `tests` directory.

- **Tests with HTML Report**:

  ```bash
  make test-html
  ```

  This will run the tests and generate an HTML report.

- **Tests with Coverage**:
  ```bash
  make test-coverage
  ```
  This will run the tests and generate a coverage report in XML format.


## CodeRabbit - AI Code Reviews

CodeRabbit reviews are enabled for the repo.

Refer to the below guide for CodeRabbit commands to use, to do incremental reviews, full reviews or summaries etc. -
https://docs.coderabbit.ai/reference/review-commands/

Refer to the below guide to do any custom code review configurations for your repository -
https://docs.coderabbit.ai/getting-started/configure-coderabbit/


## VSCode Development Container (Optional)

If you prefer a **VSCode Dev Container** for consistent environments:

1. **Install Docker** (Required)

   - Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) as it's required for Dev Containers.
   - If you're using Nvidia, you must authenticate to DockerHub. Request a DockerHub license through DL [access-dockerhub](https://dlrequest/GroupID/Groups/Properties?identity=OGFlZmI2YjQwZWQwNDkyNGI0YTg5NWIxYjljYjE1ZGR8Z3JvdXA=).
   - Make sure Docker is running before proceeding.

2. **Install VSCode Remote Extension Pack**

   - [Remote Development Extension Pack](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.vscode-remote-extensionpack)

3. **Share SSH Keys**

   - [Guide](https://code.visualstudio.com/remote/advancedcontainers/sharing-git-credentials#_using-ssh-keys)

4. **Open the Project**

   - Open the project folder in VSCode.

5. **Rebuild Dev Container**

   - **View** > **Command Palette** >
     `DevContainer: Rebuild Without Cache And Reopen In Container...`

6. **Done**
   - Wait for the container setup to finish. You're ready to code!

## Updating License Information

To update the third-party license information file, run:

```bash
make update-licensecheck
```

This command will scan dependencies and update the `LICENSE-3rd-party.txt` file with the latest license information.

## Versioning and Packaging

This section outlines the steps to release a new version of the project.

### Prerequisites

- Ensure you have the necessary permissions to push to the `main` branch.
- Ensure your local repository is up-to-date with the `main` branch.

### Steps to Release a New Version

1. **Switch to the `main` branch:**

   Make sure you are on the `main` branch before proceeding.

   ```bash
   git switch main
   git pull origin main
   ```

2. **Choose the Version Bump Type:**

   Decide whether the release is a patch, minor, or major update. Use the corresponding `make` command:

   - For a patch release:
     ```bash
     make bump-patch
     ```
   - For a minor release:
     ```bash
     make bump-minor
     ```
   - For a major release:
     ```bash
     make bump-major
     ```

3. **Push Changes and Tags:**

   After bumping the version, push the changes and tags to the remote repository:

   ```bash
   git push
   git push --tags
   ```

4. **Trigger the Release Pipeline:**

   Pushing the changes and tags will automatically trigger the GitLab CI/CD pipeline to release the new version.
