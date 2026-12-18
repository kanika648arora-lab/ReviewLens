"""Reusable Black & White UI components for ReviewLens."""

from __future__ import annotations

import queue
import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, List, Optional, Tuple

from ui.theme import Theme


def apply_button_variant(btn: tk.Button, variant: str) -> None:
    """Apply or switch a flat Black & White button variant safely with hover bindings."""
    if variant == "primary":
        bg, fg, hover_bg = Theme.BLACK, Theme.WHITE, Theme.BLACK_HOVER
        border_col, relief_border = Theme.BLACK, 0
    elif variant == "on_black":
        bg, fg, hover_bg = Theme.WHITE, Theme.BLACK, "#E4E4E7"
        border_col, relief_border = Theme.WHITE, 0
    elif variant == "ghost_on_black":
        bg, fg, hover_bg = Theme.BLACK_ELEVATED, Theme.WHITE, Theme.BLACK_HOVER
        border_col, relief_border = Theme.BLACK_DIVIDER, 1
    else:
        bg, fg, hover_bg = Theme.WHITE, Theme.BLACK, Theme.SURFACE_ALT
        border_col, relief_border = Theme.BORDER_DARK, 1

    btn.configure(
        bg=bg,
        fg=fg,
        activebackground=hover_bg,
        activeforeground=fg,
        highlightthickness=relief_border,
        highlightbackground=border_col,
        highlightcolor=border_col,
    )

    def _on_enter(_e: tk.Event) -> None:
        if str(btn["state"]) != "disabled":
            btn.configure(bg=hover_bg)

    def _on_leave(_e: tk.Event) -> None:
        btn.configure(bg=bg)

    btn.bind("<Enter>", _on_enter)
    btn.bind("<Leave>", _on_leave)


def make_button(
    parent: tk.Widget,
    text: str,
    command: Callable[[], None],
    variant: str = "primary",
    padx: int = 16,
    pady: int = 8,
    font: tuple = Theme.SMALL_BOLD,
) -> tk.Button:
    """Create a flat, high-contrast Black & White button with hover states."""
    btn = tk.Button(
        parent,
        text=text,
        command=command,
        relief="flat",
        bd=0,
        cursor="hand2",
        font=font,
        padx=padx,
        pady=pady,
    )
    apply_button_variant(btn, variant)
    return btn


class ScrollablePage(tk.Frame):
    """Scrollable workspace container supporting mousewheel scrolling and thread-safe UI queue."""

    def __init__(self, parent: tk.Widget, bg: str = Theme.BG_WORKSPACE) -> None:
        super().__init__(parent, bg=bg)
        self._ui_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._destroyed = False
        self._poll_job: Optional[str] = None

        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(
            self,
            orient="vertical",
            command=self.canvas.yview,
            style="ReviewLens.Vertical.TScrollbar",
        )
        self.body = tk.Frame(self.canvas, bg=bg)
        self._window_id = self.canvas.create_window((0, 0), window=self.body, anchor="nw")

        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.body.bind("<Configure>", self._on_body_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._bind_mousewheel(self.canvas)
        self._bind_mousewheel(self.body)
        self._schedule_queue_poll()

    def post_to_ui(self, fn: Callable[[], None]) -> None:
        """Safely enqueue a UI callback from a background worker thread."""
        if not self._destroyed:
            self._ui_queue.put(fn)

    def drain_ui_queue(self) -> None:
        """Execute all pending queued UI callbacks on the main thread."""
        if self._destroyed:
            return
        while True:
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if not self._destroyed and self.winfo_exists():
                    fn()
            except tk.TclError:
                pass

    def _schedule_queue_poll(self) -> None:
        if not self._destroyed:
            self._poll_job = self.after(50, self._poll_ui_queue)

    def _poll_ui_queue(self) -> None:
        self.drain_ui_queue()
        self._schedule_queue_poll()

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            self._destroyed = True
            if self._poll_job is not None:
                try:
                    self.after_cancel(self._poll_job)
                except tk.TclError:
                    pass
                self._poll_job = None

    def _on_body_configure(self, _event: tk.Event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self._window_id, width=event.width)

    def _bind_mousewheel(self, widget: tk.Widget) -> None:
        widget.bind("<Enter>", lambda _e: self._activate_wheel(), add="+")
        widget.bind("<Leave>", lambda _e: self._deactivate_wheel(), add="+")

    def _activate_wheel(self) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _deactivate_wheel(self) -> None:
        self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event: tk.Event) -> None:
        # Only scroll when content exceeds viewport height
        bbox = self.canvas.bbox("all")
        if not bbox:
            return
        if bbox[3] - bbox[1] <= self.canvas.winfo_height():
            return
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class SectionCard(tk.Frame):
    """Crisp white card with a Black header strip and clean 1px border."""

    def __init__(
        self,
        parent: tk.Widget,
        title: str,
        subtitle: str = "",
        header_right_text: str = "",
    ) -> None:
        super().__init__(
            parent,
            bg=Theme.WHITE,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            bd=0,
        )
        self.header = tk.Frame(self, bg=Theme.BLACK, padx=16, pady=10)
        self.header.pack(fill="x", side="top")

        left_box = tk.Frame(self.header, bg=Theme.BLACK)
        left_box.pack(side="left", fill="x", expand=True)

        self.title_lbl = tk.Label(
            left_box,
            text=title,
            bg=Theme.BLACK,
            fg=Theme.TEXT_ON_BLACK,
            font=Theme.CARD_HEADER,
            anchor="w",
        )
        self.title_lbl.pack(side="left")

        if subtitle:
            self.subtitle_lbl = tk.Label(
                left_box,
                text=f"  ·  {subtitle}",
                bg=Theme.BLACK,
                fg=Theme.TEXT_MUTED_ON_BLACK,
                font=Theme.SMALL,
                anchor="w",
            )
            self.subtitle_lbl.pack(side="left")
        else:
            self.subtitle_lbl = None

        self.header_right = tk.Frame(self.header, bg=Theme.BLACK)
        self.header_right.pack(side="right")

        self.right_lbl = None
        if header_right_text:
            self.right_lbl = tk.Label(
                self.header_right,
                text=header_right_text,
                bg=Theme.BLACK,
                fg=Theme.TEXT_MUTED_ON_BLACK,
                font=Theme.MICRO,
            )
            self.right_lbl.pack(side="right")

        self.content = tk.Frame(self, bg=Theme.WHITE, padx=16, pady=14)
        self.content.pack(fill="both", expand=True)


class KPICard(tk.Frame):
    """Clean high-contrast monochrome KPI metric card."""

    def __init__(self, parent: tk.Widget, title: str, initial_value: str = "--", subtext: str = "") -> None:
        super().__init__(
            parent,
            bg=Theme.WHITE,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            bd=0,
        )
        # Sleek black top strip for header consistency
        top_bar = tk.Frame(self, bg=Theme.BLACK, padx=14, pady=6)
        top_bar.pack(fill="x", side="top")
        self.title_lbl = tk.Label(
            top_bar,
            text=title.upper(),
            bg=Theme.BLACK,
            fg=Theme.TEXT_ON_BLACK,
            font=Theme.MICRO,
            anchor="w",
        )
        self.title_lbl.pack(side="left")

        body = tk.Frame(self, bg=Theme.WHITE, padx=14, pady=12)
        body.pack(fill="both", expand=True)

        self.value_lbl = tk.Label(
            body,
            text=initial_value,
            bg=Theme.WHITE,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.KPI_VALUE,
            anchor="w",
        )
        self.value_lbl.pack(fill="x", anchor="w")

        self.sub_lbl = tk.Label(
            body,
            text=subtext,
            bg=Theme.WHITE,
            fg=Theme.TEXT_MUTED,
            font=Theme.SMALL,
            anchor="w",
        )
        self.sub_lbl.pack(fill="x", anchor="w", pady=(3, 0))

    def set_data(self, value: str, subtext: str = "") -> None:
        self.value_lbl.configure(text=value)
        if subtext is not None:
            self.sub_lbl.configure(text=subtext)


class MonochromeProgressBar(tk.Canvas):
    """Smooth Black & White horizontal progress indicator."""

    def __init__(
        self,
        parent: tk.Widget,
        height: int = 12,
        track_color: str = Theme.CHART_TRACK,
        fill_color: str = Theme.BLACK,
    ) -> None:
        super().__init__(
            parent,
            height=height,
            bg=Theme.WHITE,
            highlightthickness=0,
            bd=0,
        )
        self._height = height
        self._track_color = track_color
        self._fill_color = fill_color
        self._ratio = 0.0
        self.bind("<Configure>", lambda _e: self._redraw())

    def set_progress(self, ratio: float) -> None:
        self._ratio = max(0.0, min(1.0, float(ratio)))
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w = max(self.winfo_width(), 20)
        h = self._height
        self.create_rectangle(0, 0, w, h, fill=self._track_color, outline="")
        fill_w = int(w * self._ratio)
        if fill_w > 0:
            self.create_rectangle(0, 0, fill_w, h, fill=self._fill_color, outline="")


class BlackSidebar(tk.Frame):
    """Pure Black navigation sidebar matching the 4-section ReviewLens design."""

    NAV_ITEMS: List[Tuple[str, str, str, str]] = [
        ("overview", "01", "Overview", "Summary and sentiment statistics"),
        ("analyzer", "02", "Review Analyzer", "Individual and batch predictions"),
        ("dataset", "03", "Dataset Manager", "Upload, inspect and clean data"),
        ("performance", "04", "Model Performance", "Training results and evaluation"),
    ]

    def __init__(
        self,
        parent: tk.Widget,
        on_navigate: Callable[[str], None],
        on_open_settings: Callable[[], None],
        width: int = 270,
    ) -> None:
        super().__init__(parent, bg=Theme.BLACK, width=width)
        self.pack_propagate(False)
        self._on_navigate = on_navigate
        self._nav_widgets: Dict[str, dict] = {}
        self._active_key = "overview"

        # Brand Header
        brand_frame = tk.Frame(self, bg=Theme.BLACK, padx=20, pady=22)
        brand_frame.pack(fill="x")

        title_row = tk.Frame(brand_frame, bg=Theme.BLACK)
        title_row.pack(fill="x")

        badge = tk.Label(
            title_row,
            text="RL",
            bg=Theme.WHITE,
            fg=Theme.BLACK,
            font=(Theme.FONT_FAMILY, 10, "bold"),
            padx=7,
            pady=3,
        )
        badge.pack(side="left", padx=(0, 10))

        tk.Label(
            title_row,
            text="ReviewLens",
            bg=Theme.BLACK,
            fg=Theme.WHITE,
            font=(Theme.FONT_FAMILY, 16, "bold"),
        ).pack(side="left")

        tk.Label(
            brand_frame,
            text="SENTIMENT INTELLIGENCE",
            bg=Theme.BLACK,
            fg=Theme.TEXT_MUTED_ON_BLACK,
            font=(Theme.FONT_FAMILY, 8, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(8, 0))

        tk.Frame(self, bg=Theme.BLACK_DIVIDER, height=1).pack(fill="x", padx=16, pady=(0, 16))

        # 4 Navigation Sections
        nav_container = tk.Frame(self, bg=Theme.BLACK, padx=14)
        nav_container.pack(fill="both", expand=True)

        for key, num, title, subtitle in self.NAV_ITEMS:
            card = tk.Frame(nav_container, bg=Theme.BLACK, padx=14, pady=12, cursor="hand2")
            card.pack(fill="x", pady=4)

            top_line = tk.Frame(card, bg=Theme.BLACK)
            top_line.pack(fill="x")

            title_lbl = tk.Label(
                top_line,
                text=title,
                bg=Theme.BLACK,
                fg=Theme.WHITE,
                font=Theme.NAV_TITLE,
                anchor="w",
            )
            title_lbl.pack(side="left", fill="x", expand=True)

            num_lbl = tk.Label(
                top_line,
                text=num,
                bg=Theme.BLACK,
                fg=Theme.TEXT_MUTED_ON_BLACK,
                font=Theme.SMALL_BOLD,
            )
            num_lbl.pack(side="right")

            sub_lbl = tk.Label(
                card,
                text=subtitle,
                bg=Theme.BLACK,
                fg=Theme.TEXT_MUTED_ON_BLACK,
                font=Theme.NAV_SUB,
                anchor="w",
            )
            sub_lbl.pack(fill="x", pady=(2, 0))

            widgets = {
                "card": card,
                "top": top_line,
                "title": title_lbl,
                "num": num_lbl,
                "sub": sub_lbl,
            }
            self._nav_widgets[key] = widgets

            for w in widgets.values():
                w.bind("<Button-1>", lambda _e, k=key: self._select(k))
                w.bind("<Enter>", lambda _e, k=key: self._hover(k, True))
                w.bind("<Leave>", lambda _e, k=key: self._hover(k, False))

        # Sidebar Footer (Settings)
        tk.Frame(self, bg=Theme.BLACK_DIVIDER, height=1).pack(fill="x", padx=16, pady=(8, 8))
        footer_box = tk.Frame(self, bg=Theme.BLACK, padx=14, pady=12)
        footer_box.pack(fill="x", side="bottom")

        settings_btn = make_button(
            footer_box,
            text="⚙   Settings & Info",
            command=on_open_settings,
            variant="ghost_on_black",
            padx=12,
            pady=9,
            font=Theme.SMALL_BOLD,
        )
        settings_btn.pack(fill="x")

        self.set_active("overview")

    def _select(self, key: str) -> None:
        self.set_active(key)
        self._on_navigate(key)

    def _hover(self, key: str, entering: bool) -> None:
        if key == self._active_key:
            return
        bg = Theme.BLACK_ELEVATED if entering else Theme.BLACK
        w = self._nav_widgets[key]
        w["card"].configure(bg=bg)
        w["top"].configure(bg=bg)
        w["title"].configure(bg=bg)
        w["num"].configure(bg=bg)
        w["sub"].configure(bg=bg)

    def set_active(self, active_key: str) -> None:
        self._active_key = active_key
        for key, w in self._nav_widgets.items():
            if key == active_key:
                bg, fg_title, fg_sub = Theme.WHITE, Theme.BLACK, Theme.TEXT_SECONDARY
            else:
                bg, fg_title, fg_sub = Theme.BLACK, Theme.WHITE, Theme.TEXT_MUTED_ON_BLACK
            w["card"].configure(bg=bg)
            w["top"].configure(bg=bg)
            w["title"].configure(bg=bg, fg=fg_title)
            w["num"].configure(bg=bg, fg=fg_sub)
            w["sub"].configure(bg=bg, fg=fg_sub)


class BlackHeaderBar(tk.Frame):
    """Full-width pure Black top application header."""

    def __init__(self, parent: tk.Widget, on_quick_analyze: Callable[[], None]) -> None:
        super().__init__(parent, bg=Theme.BLACK, padx=24, pady=14)
        self.pack_propagate(True)

        left = tk.Frame(self, bg=Theme.BLACK)
        left.pack(side="left", fill="x", expand=True)

        self.page_title = tk.Label(
            left,
            text="Overview",
            bg=Theme.BLACK,
            fg=Theme.WHITE,
            font=Theme.H2,
            anchor="w",
        )
        self.page_title.pack(anchor="w")

        self.page_subtitle = tk.Label(
            left,
            text="ReviewLens sentiment summary and dataset overview",
            bg=Theme.BLACK,
            fg=Theme.TEXT_MUTED_ON_BLACK,
            font=Theme.SMALL,
            anchor="w",
        )
        self.page_subtitle.pack(anchor="w", pady=(2, 0))

        right = tk.Frame(self, bg=Theme.BLACK)
        right.pack(side="right")

        self.status_badge = tk.Label(
            right,
            text="● Model Status: Checking...",
            bg=Theme.BLACK_ELEVATED,
            fg=Theme.WHITE,
            font=Theme.SMALL_BOLD,
            padx=12,
            pady=6,
            highlightthickness=1,
            highlightbackground=Theme.BLACK_DIVIDER,
        )
        self.status_badge.pack(side="left", padx=(0, 12))

        self.quick_btn = make_button(
            right,
            text="Analyze Review →",
            command=on_quick_analyze,
            variant="on_black",
            padx=14,
            pady=6,
            font=Theme.SMALL_BOLD,
        )
        self.quick_btn.pack(side="left")

    def set_section(self, title: str, subtitle: str) -> None:
        self.page_title.configure(text=title)
        self.page_subtitle.configure(text=subtitle)

    def set_model_status(self, text: str) -> None:
        self.status_badge.configure(text=text)


class BlackFooterBar(tk.Frame):
    """Full-width pure Black application footer bar."""

    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent, bg=Theme.BLACK, padx=24, pady=8)

        self.left_lbl = tk.Label(
            self,
            text="ReviewLens  ·  TF-IDF + Logistic Regression Sentiment Classifier",
            bg=Theme.BLACK,
            fg=Theme.TEXT_MUTED_ON_BLACK,
            font=Theme.MICRO,
            anchor="w",
        )
        self.left_lbl.pack(side="left")

        self.right_lbl = tk.Label(
            self,
            text="Model: models/sentiment_model.pkl",
            bg=Theme.BLACK,
            fg=Theme.WHITE,
            font=Theme.MICRO,
            anchor="e",
        )
        self.right_lbl.pack(side="right")

    def set_status(self, message: str) -> None:
        self.right_lbl.configure(text=message)
