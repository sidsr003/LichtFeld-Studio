# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Placeholder for repairing selected regions of a trained scene."""

import lichtfeld as lf

from .types import Panel


class SelectiveRefinementPanel(Panel):
    """Main-panel tab for selective refinement. Recording is not implemented yet."""

    id = "lfs.selective_refinement"
    label = "selective_refinement.title"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 22  # Directly after Training (20).
    template = "rmlui/selective_refinement.rml"
    height_mode = lf.ui.PanelHeightMode.FILL
    update_policy = "dirty"
