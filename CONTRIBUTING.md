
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
- [Prerequisites](#prerequisites)
- [Steps to Release a New Version](#steps-to-release-a-new-version)
- [Issue Tracking](#issue-tracking)
- [Coding Guidelines](#coding-guidelines)
- [Pull Requests](#pull-requests)
- [Signing Your Work](#signing-your-work)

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

## Prerequisites

- Ensure you have the necessary permissions to push to the `main` branch.
- Ensure your local repository is up-to-date with the `main` branch.

## Steps to Release a New Version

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


## Issue Tracking

* All enhancement, bugfix, or change requests must begin with the creation of a LogSage Issue Request.
  * The issue request must be reviewed by LogSage engineers and approved prior to code review.


## Coding Guidelines

- All source code contributions must follow the existing conventions in the relevant file, submodule, module, and project when you add new code or when you extend/fix existing functionality.

- Avoid introducing unnecessary complexity into existing code so that maintainability and readability are preserved.

- Try to keep pull requests (PRs) as concise as possible:
  - Avoid committing commented-out code.
  - Wherever possible, each PR should address a single concern. If there are several otherwise-unrelated things that should be fixed to reach a desired endpoint, our recommendation is to open several PRs and indicate the dependencies in the description. The more complex the changes are in a single PR, the more time it will take to review those changes.

- To ensure code consistency and maintainability across the project, please format and lint your code using the following tools before committing any changes:
  - We use black to automatically format Python code. It enforces a consistent style by reformatting code according to a set of rules.
  - To format your code, run:
```
black .
```
  - isort is used to sort and format import statements automatically. Ensure that your imports are ordered correctly by running:
```
isort .
```
  - ruff is a fast Python linter that helps catch common issues. Please run ruff to check for and fix linting problems:
```
ruff check .
```

- Write commit titles using imperative mood and [these rules](https://chris.beams.io/posts/git-commit/), and reference the Issue number corresponding to the PR. Following is the recommended format for commit texts:
```
#<Issue Number> - <Commit Title>

<Commit Body>
```

- Ensure that the build log is clean, meaning no warnings or errors should be present.

- Ensure that all unit tests pass prior to submitting your code.

- All OSS components must contain accompanying documentation (READMEs) describing the functionality, dependencies, and known issues.

  - See `README.md` for existing samples and plugins for reference.

- All OSS components must have an accompanying test.

  - If introducing a new component, such as a plugin, provide a test sample to verify the functionality.

- Make sure that you can contribute your work to open source (no license and/or patent conflict is introduced by your code). You will need to `sign` your commit.

- Thanks in advance for your patience as we review your contributions; we do appreciate them!


## Pull Requests
Developer workflow for code contributions is as follows:

1. Developers must first [fork](https://help.github.com/en/articles/fork-a-repo) the upstream LogSage OSS repository.

2. Git clone the forked repository and push changes to the personal fork.

  ```bash
git clone https://github.com/YOUR_USERNAME/YOUR_FORK.git LogSage 
# Checkout the targeted branch and commit changes
# Push the commits to a branch on the fork (remote).
git push -u origin <local-branch>:<remote-branch>
  ```

3. Once the code changes are staged on the fork and ready for review, a [Pull Request](https://help.github.com/en/articles/about-pull-requests) (PR) can be [requested](https://help.github.com/en/articles/creating-a-pull-request) to merge the changes from a branch of the fork into a selected branch of upstream.
  * Exercise caution when selecting the source and target branches for the PR.
    Note that versioned releases of LogSage OSS are posted to `release/` branches of the upstream repo.
  * Creation of a PR creation kicks off the code review process.
  * Atleast one LogSage engineer will be assigned for the review.
  * While under review, mark your PRs as work-in-progress by prefixing the PR title with [WIP].

4. With CI/CD process in place, the PR will be accepted and the corresponding issue closed only after adequate testing has been completed, manually, by the developer and LogSage engineer reviewing the code.


## Signing Your Work

* We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

  * Any contribution which contains commits that are not Signed-Off will not be accepted.
    
* To sign your Git commits, follow these steps:
  1. Generate a GPG Key (if you don’t have one). Run the following command to generate a new GPG key:
     
     ```bash
     $ gpg --full-generate-key
     ```
     * Select: RSA and RSA (default)
     * Choose a key size: 4096
     * Set an expiration date (or use default: no expiration)
     * Provide your full name and email (must match your Git settings)
  
  3. After generation, list your keys. Find the GPG key ID (it looks like ABCD1234EFGH5678).
     
     ```bash
     $ gpg --list-secret-keys --keyid-format=long
     ```
     
  5. Configure Git to Use Your GPG Key. Run the following commands that tell Git to sign all commits by default.
     
     ```bash
     $ git config --global user.signingkey ABCD1234EFGH5678
     $ git config --global commit.gpgsign true
     ```
     
  7. Export and add the GPG Key to GitHub/GitLab.
     
     * Export the public key:
     ```bash
     $ gpg --armor --export ABCD1234EFGH5678
     ```
     
     * Copy the output and add it to your GitHub/GitLab under:
       * GitHub: Settings → SSH and GPG keys → New GPG Key
       * GitLab: Preferences → GPG Keys

* Now, to sign off on a commit you simply use the `--gpg-sign` (or `-S`) option when committing your changes:
  
  ```bash
  $ git commit -S -m "Add cool feature."
  ```
  
  This will sign the commit message, which can be verified by running:

  ```bash
  $ git log --show-signature"
  ```

* Full text of the DCO:

  ```
    Developer Certificate of Origin
    Version 1.1
    
    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
    1 Letterman Drive
    Suite D4700
    San Francisco, CA, 94129
    
    Everyone is permitted to copy and distribute verbatim copies of this license document, but changing it is not allowed.
  ```

  ```
    Developer's Certificate of Origin 1.1
    
    By making a contribution to this project, I certify that:
    
    (a) The contribution was created in whole or in part by me and I have the right to submit it under the open source license indicated in the file; or
    
    (b) The contribution is based upon previous work that, to the best of my knowledge, is covered under an appropriate open source license and I have the right under that license to submit that work with modifications, whether created in whole or in part by me, under the same open source license (unless I am permitted to submit under a different license), as indicated in the file; or
    
    (c) The contribution was provided directly to me by some other person who certified (a), (b) or (c) and I have not modified it.
    
    (d) I understand and agree that this project and the contribution are public and that a record of the contribution (including all personal information I submit with it, including my sign-off) is maintained indefinitely and may be redistributed consistent with this project or the open source license(s) involved.
  ```

