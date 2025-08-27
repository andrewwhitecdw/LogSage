from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = fh.read().splitlines()

setup(
    name="auto-resume-policy",
    version="0.1.0",
    author="NVIDIA Corporation",
    author_email="",
    description="AI-powered system for automatic error detection, attribution, and remediation of GPU cluster job failures",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://gitlab-master.nvidia.com/helisha/auto-resume-policy",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: Other/Proprietary License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        'console_scripts': [
            'auto-resume-policy=main:main',
        ],
    },
) 