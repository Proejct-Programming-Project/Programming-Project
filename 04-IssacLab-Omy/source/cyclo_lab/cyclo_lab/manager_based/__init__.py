# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing manager-based task implementations."""

from isaaclab_tasks.utils import import_packages

##
# Register Gym environments.
##

# "locomotion" still imports the Isaac Lab 2.x ``isaaclab_tasks.manager_based`` package removed in 3.0.
_BLACKLIST_PKGS = ["utils", "locomotion"]
import_packages(__name__, _BLACKLIST_PKGS)
