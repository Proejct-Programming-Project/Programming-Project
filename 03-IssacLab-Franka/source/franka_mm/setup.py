"""Installation script for the 'franka_mm' python package."""

import os

import toml
from setuptools import find_packages, setup

# Obtain the extension data from the extension.toml file
EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

# Isaac Lab, torch, gymnasium, rsl_rl 은 Isaac Sim python 에 이미 있어 --no-deps 로 설치한다
setup(
    name="franka_mm",
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    python_requires=">=3.12,<3.13",
    packages=find_packages(),
    zip_safe=False,
)
