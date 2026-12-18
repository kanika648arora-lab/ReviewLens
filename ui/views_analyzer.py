"""Section 02: Review Analyzer view (Single Review & Batch CSV prediction modes)."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, List, Optional

import pandas as pd

from ml.acquire_dataset import DEFAULT_BATCH_SAMPLE_PATH
from ml.predictor import SentimentPredictor, SinglePrediction
from ml.preprocessing import DatasetValidationError, detect_batch_text_columns, read_csv_safely
from ui.theme import Theme
from ui.widgets import (
    MonochromeProgressBar,
    ScrollablePage,
    SectionCard,
    apply_button_variant,
    make_button,
)

SAMPLE_REVIEWS = {
    "Positive": (
        "The headphones have excellent sound quality and crisp bass. "
        "Battery life easily lasts all day and the build feels sturdy for the price. "
        "Absolutely love this product!"
    ),
    "Negative": (
        "Stopped working after three days. Cheap plastic construction, terrible audio "
        "static, and customer support never replied. Complete waste of money."
    ),
    "Mixed": (
        "Sound quality is decent for the price and battery life lasts through my workday, "
        "however the plastic creaks when adjusted and shipping took almost two weeks."
    ),
}


class ReviewAnalyzerView(ScrollablePage):
    """Individual and batch sentiment prediction workspace."""

    def __init__(
        self,
        parent: tk.Widget,
        predictor: SentimentPredictor,
        on_status_change: Callable[[str], None],
    ) -> None:
        super().__init__(parent)
        self.predictor = predictor
        self.on_status_change = on_status_change

        self._mode = "single"
        self._history: List[SinglePrediction] = []
        self._batch_raw_df: Optional[pd.DataFrame] = None
        self._batch_results_df: Optional[pd.DataFrame] = None
        self._batch_file_path: Optional[Path] = None

        container = tk.Frame(self.body, bg=Theme.BG_WORKSPACE, padx=24, pady=20)
        container.pack(fill="both", expand=True)

        # Top Mode Toggle Bar
        mode_bar = tk.Frame(container, bg=Theme.BG_WORKSPACE)
        mode_bar.pack(fill="x", pady=(0, 16))

        toggle_box = tk.Frame(
            mode_bar,
            bg=Theme.WHITE,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            padx=4,
            pady=4,
        )
        toggle_box.pack(side="left")

        self.single_tab_btn = make_button(
            toggle_box,
            "Individual Review Analysis",
            lambda: self._switch_mode("single"),
            variant="primary",
            padx=16,
            pady=7,
        )
        self.single_tab_btn.pack(side="left", padx=(0, 4))

        self.batch_tab_btn = make_button(
            toggle_box,
            "Batch CSV Analysis",
            lambda: self._switch_mode("batch"),
            variant="secondary",
            padx=16,
            pady=7,
        )
        self.batch_tab_btn.pack(side="left")

        tk.Label(
            mode_bar,
            text="Predictions powered by live models/sentiment_model.pkl",
            bg=Theme.BG_WORKSPACE,
            fg=Theme.TEXT_MUTED,
            font=Theme.SMALL,
        ).pack(side="right")

        # Sub-containers
        self.single_frame = tk.Frame(container, bg=Theme.BG_WORKSPACE)
        self.batch_frame = tk.Frame(container, bg=Theme.BG_WORKSPACE)

        self._build_single_ui(self.single_frame)
        self._build_batch_ui(self.batch_frame)

        self._switch_mode("single")

    # ------------------------------------------------------------------
    # Mode Toggle
    # ------------------------------------------------------------------
    def _switch_mode(self, mode: str) -> None:
        self._mode = mode
        if mode == "single":
            self.batch_frame.pack_forget()
            self.single_frame.pack(fill="both", expand=True)
            apply_button_variant(self.single_tab_btn, "primary")
            apply_button_variant(self.batch_tab_btn, "secondary")
        else:
            self.single_frame.pack_forget()
            self.batch_frame.pack(fill="both", expand=True)
            apply_button_variant(self.batch_tab_btn, "primary")
            apply_button_variant(self.single_tab_btn, "secondary")

    # ------------------------------------------------------------------
    # A. Individual Review Analysis
    # ------------------------------------------------------------------
    def _build_single_ui(self, parent: tk.Frame) -> None:
        # Card 1: Input Area
        input_card = SectionCard(
            parent,
            title="ReviewLens Analyzer",
            subtitle="Single Review Mode",
        )
        input_card.pack(fill="x", pady=(0, 16))

        top_bar = tk.Frame(input_card.content, bg=Theme.WHITE)
        top_bar.pack(fill="x", pady=(0, 10))
        tk.Label(
            top_bar,
            text="Paste a customer review below to classify sentiment and inspect confidence:",
            bg=Theme.WHITE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.SMALL,
        ).pack(side="left")

        sample_row = tk.Frame(top_bar, bg=Theme.WHITE)
        sample_row.pack(side="right")
        for label in ("Positive", "Negative", "Mixed"):
            make_button(
                sample_row,
                f"Sample {label}",
                lambda l=label: self._load_sample(l),
                variant="secondary",
                padx=10,
                pady=4,
                font=Theme.MICRO,
            ).pack(side="left", padx=(6, 0))

        text_wrap = tk.Frame(
            input_card.content,
            bg=Theme.WHITE,
            highlightthickness=1,
            highlightbackground=Theme.BORDER_DARK,
        )
        text_wrap.pack(fill="x", pady=(0, 12))

        self.review_input = tk.Text(
            text_wrap,
            height=6,
            wrap="word",
            bg=Theme.WHITE,
            fg=Theme.TEXT_PRIMARY,
            insertbackground=Theme.BLACK,
            font=Theme.BODY,
            relief="flat",
            padx=12,
            pady=10,
        )
        self.review_input.pack(fill="x")

        btn_bar = tk.Frame(input_card.content, bg=Theme.WHITE)
        btn_bar.pack(fill="x")

        self.analyze_btn = make_button(
            btn_bar,
            "Analyze Review",
            self._run_single_prediction,
            variant="primary",
            padx=22,
            pady=9,
        )
        self.analyze_btn.pack(side="left", padx=(0, 10))

        make_button(
            btn_bar,
            "Clear",
            self._clear_single_input,
            variant="secondary",
            padx=18,
            pady=9,
        ).pack(side="left")

        self.single_error_lbl = tk.Label(
            btn_bar,
            text="",
            bg=Theme.WHITE,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.SMALL_BOLD,
        )
        self.single_error_lbl.pack(side="right")

        # Card 2: Prediction Output
        result_card = SectionCard(
            parent,
            title="Prediction Result",
            subtitle="Probability & signal breakdown",
        )
        result_card.pack(fill="x", pady=(0, 16))

        top_res = tk.Frame(result_card.content, bg=Theme.WHITE)
        top_res.pack(fill="x", pady=(0, 14))

        self.sentiment_badge = tk.Label(
            top_res,
            text="AWAITING REVIEW",
            bg=Theme.SURFACE_ALT,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.BODY_BOLD,
            padx=14,
            pady=6,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
        )
        self.sentiment_badge.pack(side="left")

        self.confidence_summary = tk.Label(
            top_res,
            text="Enter or paste a review and click Analyze Review.",
            bg=Theme.WHITE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.BODY,
        )
        self.confidence_summary.pack(side="left", padx=(14, 0))

        # Probability Row (Image 5 style)
        prob_header = tk.Frame(result_card.content, bg=Theme.WHITE)
        prob_header.pack(fill="x", pady=(0, 6))

        self.prob_title_lbl = tk.Label(
            prob_header,
            text="Estimated positive probability",
            bg=Theme.WHITE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.SMALL,
        )
        self.prob_title_lbl.pack(side="left")

        self.prob_pct_lbl = tk.Label(
            prob_header,
            text="--",
            bg=Theme.WHITE,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.H2,
        )
        self.prob_pct_lbl.pack(side="right")

        self.prob_bar = MonochromeProgressBar(result_card.content, height=14)
        self.prob_bar.pack(fill="x", pady=(0, 8))

        self.prob_breakdown_lbl = tk.Label(
            result_card.content,
            text="Positive: --   |   Negative: --",
            bg=Theme.WHITE,
            fg=Theme.TEXT_MUTED,
            font=Theme.SMALL,
            anchor="w",
        )
        self.prob_breakdown_lbl.pack(fill="x", pady=(0, 12))

        # Top contributing n-gram signals
        tk.Frame(result_card.content, bg=Theme.SURFACE_ALT, height=1).pack(fill="x", pady=(0, 10))
        tk.Label(
            result_card.content,
            text="Top Model Feature Signals (TF-IDF x Logistic Regression Weight)",
            bg=Theme.WHITE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.SMALL_BOLD,
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        self.signals_frame = tk.Frame(result_card.content, bg=Theme.WHITE)
        self.signals_frame.pack(fill="x")
        tk.Label(
            self.signals_frame,
            text="No review analyzed yet.",
            bg=Theme.WHITE,
            fg=Theme.TEXT_MUTED,
            font=Theme.SMALL,
        ).pack(anchor="w")

        # Card 3: Recent Session Prediction History
        history_card = SectionCard(
            parent,
            title="Recent Analysis History",
            subtitle="Current session predictions",
        )
        history_card.pack(fill="x")

        hist_top = tk.Frame(history_card.content, bg=Theme.WHITE)
        hist_top.pack(fill="x", pady=(0, 8))
        tk.Label(
            hist_top,
            text="Click any row to reload that review into the analyzer.",
            bg=Theme.WHITE,
            fg=Theme.TEXT_MUTED,
            font=Theme.MICRO,
        ).pack(side="left")
        make_button(
            hist_top,
            "Clear History",
            self._clear_history,
            variant="secondary",
            padx=10,
            pady=4,
            font=Theme.MICRO,
        ).pack(side="right")

        cols = ("num", "snippet", "sentiment", "confidence")
        self.history_tree = ttk.Treeview(
            history_card.content,
            columns=cols,
            show="headings",
            height=4,
            style="ReviewLens.Treeview",
        )
        self.history_tree.heading("num", text="#")
        self.history_tree.heading("snippet", text="Review Snippet")
        self.history_tree.heading("sentiment", text="Predicted Sentiment")
        self.history_tree.heading("confidence", text="Confidence")
        self.history_tree.column("num", width=45, anchor="center", stretch=False)
        self.history_tree.column("snippet", width=540, anchor="w")
        self.history_tree.column("sentiment", width=140, anchor="center", stretch=False)
        self.history_tree.column("confidence", width=110, anchor="center", stretch=False)
        self.history_tree.pack(fill="x")
        self.history_tree.bind("<<TreeviewSelect>>", self._on_history_select)

    def _load_sample(self, label: str) -> None:
        self.review_input.delete("1.0", "end")
        self.review_input.insert("1.0", SAMPLE_REVIEWS[label])
        self._run_single_prediction()

    def _clear_single_input(self) -> None:
        self.review_input.delete("1.0", "end")
        self.single_error_lbl.configure(text="")
        self.sentiment_badge.configure(
            text="AWAITING REVIEW",
            bg=Theme.SURFACE_ALT,
            fg=Theme.TEXT_SECONDARY,
            highlightbackground=Theme.BORDER,
        )
        self.confidence_summary.configure(
            text="Enter or paste a review and click Analyze Review."
        )
        self.prob_pct_lbl.configure(text="--")
        self.prob_bar.set_progress(0.0)
        self.prob_breakdown_lbl.configure(text="Positive: --   |   Negative: --")
        for w in self.signals_frame.winfo_children():
            w.destroy()
        tk.Label(
            self.signals_frame,
            text="No review analyzed yet.",
            bg=Theme.WHITE,
            fg=Theme.TEXT_MUTED,
            font=Theme.SMALL,
        ).pack(anchor="w")

    def _run_single_prediction(self) -> None:
        self.single_error_lbl.configure(text="")
        raw = self.review_input.get("1.0", "end").strip()
        if not raw:
            self.single_error_lbl.configure(text="Please enter review text before analyzing.")
            return
        try:
            res = self.predictor.predict_single(raw)
        except Exception as exc:
            self.single_error_lbl.configure(text=str(exc))
            return

        if res.sentiment == "Positive":
            self.sentiment_badge.configure(
                text="✓  POSITIVE",
                bg=Theme.BLACK,
                fg=Theme.WHITE,
                highlightthickness=1,
                highlightbackground=Theme.BLACK,
            )
            self.confidence_summary.configure(
                text=f"Classified as Positive Sentiment ({res.confidence*100:.1f}% model confidence)"
            )
        else:
            self.sentiment_badge.configure(
                text="✕  NEGATIVE",
                bg=Theme.WHITE,
                fg=Theme.BLACK,
                highlightthickness=2,
                highlightbackground=Theme.BLACK,
            )
            self.confidence_summary.configure(
                text=f"Classified as Negative Sentiment ({res.confidence*100:.1f}% model confidence)"
            )

        self.prob_pct_lbl.configure(text=f"{res.positive_probability * 100:.1f}%")
        self.prob_bar.set_progress(res.positive_probability)
        self.prob_breakdown_lbl.configure(
            text=(
                f"Positive Probability: {res.positive_probability * 100:.2f}%   |   "
                f"Negative Probability: {res.negative_probability * 100:.2f}%"
            )
        )

        for w in self.signals_frame.winfo_children():
            w.destroy()
        if res.top_signals:
            for term, weight in res.top_signals:
                direction = "+" if weight >= 0 else "-"
                pill_bg = Theme.BLACK if weight >= 0 else Theme.WHITE
                pill_fg = Theme.WHITE if weight >= 0 else Theme.BLACK
                tk.Label(
                    self.signals_frame,
                    text=f"{direction} {term}",
                    bg=pill_bg,
                    fg=pill_fg,
                    font=Theme.MICRO,
                    padx=9,
                    pady=4,
                    highlightthickness=1,
                    highlightbackground=Theme.BLACK,
                ).pack(side="left", padx=(0, 6), pady=2)
        else:
            tk.Label(
                self.signals_frame,
                text="No high-weight vocabulary terms matched in trained TF-IDF lexicon.",
                bg=Theme.WHITE,
                fg=Theme.TEXT_MUTED,
                font=Theme.SMALL,
            ).pack(anchor="w")

        self._history.insert(0, res)
        self._history = self._history[:25]
        self._refresh_history_tree()
        self.on_status_change(
            f"Predicted {res.sentiment} ({res.confidence*100:.1f}% confidence)"
        )

    def _refresh_history_tree(self) -> None:
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        for idx, item in enumerate(self._history, start=1):
            snippet = item.cleaned_text[:105] + ("..." if len(item.cleaned_text) > 105 else "")
            self.history_tree.insert(
                "",
                "end",
                iid=str(idx - 1),
                values=(idx, snippet, item.sentiment, f"{item.confidence*100:.1f}%"),
            )

    def _on_history_select(self, _event: tk.Event) -> None:
        sel = self.history_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self._history):
            self.review_input.delete("1.0", "end")
            self.review_input.insert("1.0", self._history[idx].raw_text)

    def _clear_history(self) -> None:
        self._history.clear()
        self._refresh_history_tree()

    # ------------------------------------------------------------------
    # B. Batch Review Analysis
    # ------------------------------------------------------------------
    def _build_batch_ui(self, parent: tk.Frame) -> None:
        controls_card = SectionCard(
            parent,
            title="Batch CSV Review Analysis",
            subtitle="Upload a CSV of product reviews to classify in bulk",
        )
        controls_card.pack(fill="x", pady=(0, 14))

        action_row = tk.Frame(controls_card.content, bg=Theme.WHITE)
        action_row.pack(fill="x", pady=(0, 10))

        make_button(
            action_row,
            "Upload CSV File",
            self._browse_batch_csv,
            variant="primary",
            padx=16,
            pady=8,
        ).pack(side="left", padx=(0, 8))

        make_button(
            action_row,
            "Load Sample Test CSV (100)",
            self._load_sample_batch_csv,
            variant="secondary",
            padx=14,
            pady=8,
        ).pack(side="left", padx=(0, 14))

        tk.Label(
            action_row,
            text="Text Column:",
            bg=Theme.WHITE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.SMALL_BOLD,
        ).pack(side="left", padx=(0, 6))

        self.batch_col_var = tk.StringVar(value="")
        self.batch_col_combo = ttk.Combobox(
            action_row,
            textvariable=self.batch_col_var,
            state="readonly",
            width=20,
            style="ReviewLens.TCombobox",
        )
        self.batch_col_combo.pack(side="left", padx=(0, 12))

        self.run_batch_btn = make_button(
            action_row,
            "Run Batch Analysis",
            self._run_batch_analysis,
            variant="primary",
            padx=14,
            pady=8,
        )
        self.run_batch_btn.pack(side="left", padx=(0, 8))

        make_button(
            action_row,
            "Clear",
            self._clear_batch_results,
            variant="secondary",
            padx=12,
            pady=8,
        ).pack(side="left", padx=(0, 8))

        self.export_batch_btn = make_button(
            action_row,
            "Export Results CSV",
            self._export_batch_results,
            variant="secondary",
            padx=14,
            pady=8,
        )
        self.export_batch_btn.pack(side="right")

        self.batch_file_lbl = tk.Label(
            controls_card.content,
            text="No CSV loaded yet. Select a CSV file with a review text column.",
            bg=Theme.WHITE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.SMALL,
            anchor="w",
        )
        self.batch_file_lbl.pack(fill="x")

        # Helpful invalid CSV error banner (hidden unless error occurs)
        self.batch_error_box = tk.Label(
            controls_card.content,
            text="",
            bg=Theme.BLACK,
            fg=Theme.WHITE,
            font=Theme.SMALL,
            anchor="w",
            justify="left",
            wraplength=780,
            padx=12,
            pady=8,
        )

        # Batch Summary Mini-KPI Strip
        stats_row = tk.Frame(parent, bg=Theme.BG_WORKSPACE)
        stats_row.pack(fill="x", pady=(0, 14))
        for col in range(4):
            stats_row.columnconfigure(col, weight=1, uniform="bstat")

        self._batch_stat_labels = {}
        stat_defs = [
            ("total", "ANALYZED REVIEWS"),
            ("pos", "POSITIVE PREDICTED"),
            ("neg", "NEGATIVE PREDICTED"),
            ("conf", "AVG CONFIDENCE"),
        ]
        for idx, (key, title) in enumerate(stat_defs):
            box = tk.Frame(
                stats_row,
                bg=Theme.WHITE,
                highlightthickness=1,
                highlightbackground=Theme.BORDER,
                padx=14,
                pady=10,
            )
            box.grid(
                row=0,
                column=idx,
                sticky="nsew",
                padx=(0 if idx == 0 else 6, 0),
            )
            tk.Label(
                box, text=title, bg=Theme.WHITE, fg=Theme.TEXT_MUTED, font=Theme.MICRO, anchor="w"
            ).pack(fill="x")
            lbl = tk.Label(
                box, text="--", bg=Theme.WHITE, fg=Theme.TEXT_PRIMARY, font=Theme.KPI_VALUE_SM, anchor="w"
            )
            lbl.pack(fill="x", pady=(2, 0))
            self._batch_stat_labels[key] = lbl

        # Batch Results Table Card (with Search & Filter)
        table_card = SectionCard(
            parent,
            title="Batch Prediction Results",
            subtitle="Search, filter, inspect, and export predictions",
        )
        table_card.pack(fill="both", expand=True)

        filter_bar = tk.Frame(table_card.content, bg=Theme.WHITE)
        filter_bar.pack(fill="x", pady=(0, 10))

        tk.Label(
            filter_bar, text="Search:", bg=Theme.WHITE, fg=Theme.TEXT_SECONDARY, font=Theme.SMALL_BOLD
        ).pack(side="left", padx=(0, 6))

        self.batch_search_var = tk.StringVar()
        self.batch_search_var.trace_add("write", lambda *_: self._apply_batch_filters())
        search_entry = tk.Entry(
            filter_bar,
            textvariable=self.batch_search_var,
            bg=Theme.WHITE,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.SMALL,
            relief="flat",
            highlightthickness=1,
            highlightbackground=Theme.BORDER_DARK,
            width=34,
        )
        search_entry.pack(side="left", ipady=5, padx=(0, 14))

        tk.Label(
            filter_bar, text="Sentiment:", bg=Theme.WHITE, fg=Theme.TEXT_SECONDARY, font=Theme.SMALL_BOLD
        ).pack(side="left", padx=(0, 6))

        self.batch_filter_var = tk.StringVar(value="All")
        filter_combo = ttk.Combobox(
            filter_bar,
            textvariable=self.batch_filter_var,
            values=["All", "Positive", "Negative"],
            state="readonly",
            width=14,
            style="ReviewLens.TCombobox",
        )
        filter_combo.pack(side="left")
        filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_batch_filters())

        self.batch_visible_lbl = tk.Label(
            filter_bar,
            text="Showing 0 rows",
            bg=Theme.WHITE,
            fg=Theme.TEXT_MUTED,
            font=Theme.SMALL,
        )
        self.batch_visible_lbl.pack(side="right")

        tree_frame = tk.Frame(table_card.content, bg=Theme.WHITE)
        tree_frame.pack(fill="both", expand=True)

        bcols = ("row_number", "review_text", "predicted_sentiment", "confidence", "pos_prob")
        self.batch_tree = ttk.Treeview(
            tree_frame,
            columns=bcols,
            show="headings",
            height=11,
            style="ReviewLens.Treeview",
        )
        self.batch_tree.heading("row_number", text="#")
        self.batch_tree.heading("review_text", text="Review Text")
        self.batch_tree.heading("predicted_sentiment", text="Predicted Sentiment")
        self.batch_tree.heading("confidence", text="Confidence (%)")
        self.batch_tree.heading("pos_prob", text="Positive Prob (%)")

        self.batch_tree.column("row_number", width=50, anchor="center", stretch=False)
        self.batch_tree.column("review_text", width=430, anchor="w")
        self.batch_tree.column("predicted_sentiment", width=140, anchor="center", stretch=False)
        self.batch_tree.column("confidence", width=110, anchor="center", stretch=False)
        self.batch_tree.column("pos_prob", width=120, anchor="center", stretch=False)

        vsb = ttk.Scrollbar(
            tree_frame,
            orient="vertical",
            command=self.batch_tree.yview,
            style="ReviewLens.Vertical.TScrollbar",
        )
        self.batch_tree.configure(yscrollcommand=vsb.set)
        self.batch_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.batch_tree.bind("<<TreeviewSelect>>", self._on_batch_row_select)

        self.batch_detail_lbl = tk.Label(
            table_card.content,
            text="Select any predicted row above to read the full review text.",
            bg=Theme.SURFACE_SUBTLE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.SMALL,
            anchor="w",
            justify="left",
            wraplength=780,
            padx=12,
            pady=8,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
        )
        self.batch_detail_lbl.pack(fill="x", pady=(10, 0))

    def _show_batch_error(self, msg: Optional[str]) -> None:
        if msg:
            self.batch_error_box.configure(text=f"CSV Validation Error: {msg}")
            self.batch_error_box.pack(fill="x", pady=(10, 0))
        else:
            self.batch_error_box.pack_forget()

    def _browse_batch_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Reviews CSV File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self._load_batch_csv(Path(path))

    def _load_sample_batch_csv(self) -> None:
        if not DEFAULT_BATCH_SAMPLE_PATH.is_file():
            self._show_batch_error(
                f"Sample batch file not found at {DEFAULT_BATCH_SAMPLE_PATH}."
            )
            return
        self._load_batch_csv(DEFAULT_BATCH_SAMPLE_PATH, auto_run=True)

    def _load_batch_csv(self, path: Path, auto_run: bool = False) -> None:
        self._show_batch_error(None)
        try:
            df = read_csv_safely(path)
            candidates = detect_batch_text_columns(df)
            if not candidates:
                raise DatasetValidationError(
                    f"'{path.name}' contains no text columns suitable for sentiment analysis. "
                    f"Columns found: {list(df.columns)}"
                )
        except DatasetValidationError as exc:
            self._batch_raw_df = None
            self.batch_col_combo.configure(values=[])
            self.batch_col_var.set("")
            self._show_batch_error(str(exc))
            return
        except Exception as exc:
            self._show_batch_error(f"Unexpected error reading '{path.name}': {exc}")
            return

        self._batch_raw_df = df
        self._batch_file_path = path
        self.batch_col_combo.configure(values=[str(c) for c in df.columns])
        self.batch_col_var.set(str(candidates[0]))
        self.batch_file_lbl.configure(
            text=f"Loaded: {path.name}  ({len(df):,} rows, {len(df.columns)} columns)"
        )
        self.on_status_change(f"Loaded batch CSV: {path.name} ({len(df):,} rows)")
        if auto_run:
            self._run_batch_analysis()

    def _run_batch_analysis(self) -> None:
        self._show_batch_error(None)
        if self._batch_raw_df is None:
            self._show_batch_error("Please upload or load a CSV file first.")
            return
        if not self.predictor.is_loaded:
            self._show_batch_error("Model is not loaded yet. Train or load the model first.")
            return

        col = self.batch_col_var.get() or None
        self.run_batch_btn.configure(state="disabled", text="Analyzing...")
        self.on_status_change("Running batch sentiment predictions...")

        df_copy = self._batch_raw_df

        def worker() -> None:
            try:
                res_df, summary = self.predictor.predict_batch_dataframe(
                    df_copy, text_column=col
                )
                self.post_to_ui(lambda: self._on_batch_complete(res_df, summary))
            except Exception as exc:
                self.post_to_ui(lambda e=exc: self._on_batch_failed(str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_batch_complete(self, res_df: pd.DataFrame, summary: dict) -> None:
        self.run_batch_btn.configure(state="normal", text="Run Batch Analysis")
        self._batch_results_df = res_df

        self._batch_stat_labels["total"].configure(text=f"{summary['analyzed_count']:,}")
        self._batch_stat_labels["pos"].configure(
            text=f"{summary['positive_count']:,} ({summary['positive_pct']}%)"
        )
        self._batch_stat_labels["neg"].configure(
            text=f"{summary['negative_count']:,} ({summary['negative_pct']}%)"
        )
        self._batch_stat_labels["conf"].configure(text=f"{summary['avg_confidence']}%")

        self._apply_batch_filters()
        self.on_status_change(
            f"Batch complete: {summary['analyzed_count']:,} reviews analyzed "
            f"({summary['positive_pct']}% positive)"
        )

    def _on_batch_failed(self, err_msg: str) -> None:
        self.run_batch_btn.configure(state="normal", text="Run Batch Analysis")
        self._show_batch_error(err_msg)
        self.on_status_change("Batch analysis failed — check CSV format.")

    def _apply_batch_filters(self) -> None:
        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)
        if self._batch_results_df is None or self._batch_results_df.empty:
            self.batch_visible_lbl.configure(text="Showing 0 rows")
            return

        df = self._batch_results_df
        sentiment_filter = self.batch_filter_var.get()
        query = self.batch_search_var.get().strip().lower()

        filtered = df
        if sentiment_filter in {"Positive", "Negative"}:
            filtered = filtered[filtered["predicted_sentiment"] == sentiment_filter]
        if query:
            filtered = filtered[
                filtered["review_text"].str.lower().str.contains(query, regex=False, na=False)
            ]

        max_display = 500
        shown = filtered.head(max_display)
        for row in shown.itertuples(index=False):
            snippet = row.review_text.replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            self.batch_tree.insert(
                "",
                "end",
                iid=str(row.row_number - 1),
                values=(
                    row.row_number,
                    snippet,
                    row.predicted_sentiment,
                    f"{row.confidence:.2f}%",
                    f"{row.positive_probability:.2f}%",
                ),
            )

        suffix = f" (capped at {max_display})" if len(filtered) > max_display else ""
        self.batch_visible_lbl.configure(
            text=f"Showing {len(shown):,} of {len(filtered):,} matching row(s){suffix}"
        )

    def _on_batch_row_select(self, _event: tk.Event) -> None:
        if self._batch_results_df is None:
            return
        sel = self.batch_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self._batch_results_df):
            row = self._batch_results_df.iloc[idx]
            self.batch_detail_lbl.configure(
                text=(
                    f"Row #{row['row_number']} · {row['predicted_sentiment']} "
                    f"({row['confidence']:.2f}% confidence) — {row['review_text']}"
                )
            )

    def _clear_batch_results(self) -> None:
        self._batch_results_df = None
        self.batch_search_var.set("")
        self.batch_filter_var.set("All")
        self._show_batch_error(None)
        for lbl in self._batch_stat_labels.values():
            lbl.configure(text="--")
        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)
        self.batch_visible_lbl.configure(text="Showing 0 rows")
        self.batch_detail_lbl.configure(
            text="Select any predicted row above to read the full review text."
        )

    def _export_batch_results(self) -> None:
        if self._batch_results_df is None or self._batch_results_df.empty:
            messagebox.showinfo(
                "No Batch Results",
                "Run batch sentiment analysis on a CSV file before exporting results.",
            )
            return
        save_path = filedialog.asksaveasfilename(
            title="Export Batch Predictions as CSV",
            defaultextension=".csv",
            initialfile="reviewlens_batch_predictions.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not save_path:
            return
        self._batch_results_df.to_csv(save_path, index=False, encoding="utf-8")
        self.on_status_change(f"Exported batch predictions to {Path(save_path).name}")
        messagebox.showinfo(
            "Export Successful",
            f"Saved {len(self._batch_results_df):,} analyzed reviews to:\n{save_path}",
        )
