"""Strict monochrome Black & White theme tokens and ttk styling for ReviewLens."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


class Theme:
    """Centralized Black & White palette and typography configuration."""

    # Pure Monochrome Surfaces (Headers, Footers, Sidebar = Black)
    BLACK = "#0A0A0A"
    BLACK_PURE = "#000000"
    BLACK_ELEVATED = "#171717"
    BLACK_HOVER = "#262626"
    BLACK_DIVIDER = "#27272A"

    WHITE = "#FFFFFF"
    BG_WORKSPACE = "#F4F4F5"
    SURFACE_SUBTLE = "#FAFAFA"
    SURFACE_ALT = "#F0F0F2"

    # Borders
    BORDER = "#DCDCE0"
    BORDER_DARK = "#171717"

    # Text
    TEXT_PRIMARY = "#0A0A0A"
    TEXT_SECONDARY = "#52525B"
    TEXT_MUTED = "#71717A"
    TEXT_ON_BLACK = "#FFFFFF"
    TEXT_MUTED_ON_BLACK = "#A1A1AA"

    # Chart monochrome fills
    CHART_POS = "#111111"
    CHART_NEG = "#737373"
    CHART_TRACK = "#E4E4E7"
    CHART_GRID = "#EFEFEF"

    # Typography
    FONT_FAMILY = "Segoe UI"
    FONT_MONO = "Consolas"

    H1 = (FONT_FAMILY, 18, "bold")
    H2 = (FONT_FAMILY, 14, "bold")
    H3 = (FONT_FAMILY, 11, "bold")
    CARD_HEADER = (FONT_FAMILY, 10, "bold")
    BODY = (FONT_FAMILY, 10)
    BODY_BOLD = (FONT_FAMILY, 10, "bold")
    SMALL = (FONT_FAMILY, 9)
    SMALL_BOLD = (FONT_FAMILY, 9, "bold")
    MICRO = (FONT_FAMILY, 8)
    KPI_VALUE = (FONT_FAMILY, 22, "bold")
    KPI_VALUE_SM = (FONT_FAMILY, 16, "bold")
    NAV_TITLE = (FONT_FAMILY, 10, "bold")
    NAV_SUB = (FONT_FAMILY, 8)


def apply_ttk_styles(root: tk.Tk) -> None:
    """Configure ttk styles in strict Black & White."""
    style = ttk.Style(root)
    style.theme_use("clam")

    # Treeview (Tables with Black Headers & White Rows)
    style.configure(
        "ReviewLens.Treeview",
        background=Theme.WHITE,
        foreground=Theme.TEXT_PRIMARY,
        fieldbackground=Theme.WHITE,
        borderwidth=0,
        relief="flat",
        rowheight=32,
        font=Theme.SMALL,
    )
    style.map(
        "ReviewLens.Treeview",
        background=[("selected", Theme.BLACK)],
        foreground=[("selected", Theme.WHITE)],
    )
    style.configure(
        "ReviewLens.Treeview.Heading",
        background=Theme.BLACK,
        foreground=Theme.WHITE,
        borderwidth=0,
        relief="flat",
        padding=(10, 8),
        font=Theme.SMALL_BOLD,
    )
    style.map(
        "ReviewLens.Treeview.Heading",
        background=[("active", Theme.BLACK_ELEVATED)],
        foreground=[("active", Theme.WHITE)],
    )

    # Scrollbar
    style.configure(
        "ReviewLens.Vertical.TScrollbar",
        background="#D4D4D8",
        troughcolor=Theme.SURFACE_SUBTLE,
        bordercolor=Theme.SURFACE_SUBTLE,
        arrowcolor=Theme.BLACK,
        relief="flat",
        width=10,
    )
    style.configure(
        "ReviewLens.Horizontal.TScrollbar",
        background="#D4D4D8",
        troughcolor=Theme.SURFACE_SUBTLE,
        bordercolor=Theme.SURFACE_SUBTLE,
        arrowcolor=Theme.BLACK,
        relief="flat",
        height=10,
    )

    # Combobox
    style.configure(
        "ReviewLens.TCombobox",
        fieldbackground=Theme.WHITE,
        background=Theme.WHITE,
        foreground=Theme.TEXT_PRIMARY,
        bordercolor=Theme.BORDER,
        arrowcolor=Theme.BLACK,
        padding=6,
    )
    style.map(
        "ReviewLens.TCombobox",
        fieldbackground=[("readonly", Theme.WHITE)],
        selectbackground=[("readonly", Theme.BLACK)],
        selectforeground=[("readonly", Theme.WHITE)],
    )
