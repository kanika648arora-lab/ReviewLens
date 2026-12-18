"""Section 01: Overview view (KPI summary, 1 distribution chart, Dataset Info panel)."""

from __future__ import annotations

import tkinter as tk
from typing import Callable, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ui.theme import Theme
from ui.widgets import KPICard, ScrollablePage, SectionCard, make_button


class OverviewView(ScrollablePage):
    """Dashboard overview with summary metrics, distribution chart, and dataset info."""

    def __init__(
        self,
        parent: tk.Widget,
        on_navigate: Callable[[str], None],
    ) -> None:
        super().__init__(parent)
        self._on_navigate = on_navigate
        self._canvas_widget: Optional[FigureCanvasTkAgg] = None

        container = tk.Frame(self.body, bg=Theme.BG_WORKSPACE, padx=24, pady=20)
        container.pack(fill="both", expand=True)

        # Row 1: 4 KPI Cards
        kpi_row = tk.Frame(container, bg=Theme.BG_WORKSPACE)
        kpi_row.pack(fill="x", pady=(0, 18))
        for col in range(4):
            kpi_row.columnconfigure(col, weight=1, uniform="kpi")

        self.kpi_total = KPICard(kpi_row, "Total Cleaned Reviews", "--", "Waiting for dataset")
        self.kpi_total.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        self.kpi_pos = KPICard(kpi_row, "Positive Reviews", "--", "--")
        self.kpi_pos.grid(row=0, column=1, sticky="nsew", padx=5)

        self.kpi_neg = KPICard(kpi_row, "Negative Reviews", "--", "--")
        self.kpi_neg.grid(row=0, column=2, sticky="nsew", padx=5)

        self.kpi_acc = KPICard(kpi_row, "Model Accuracy", "--", "--")
        self.kpi_acc.grid(row=0, column=3, sticky="nsew", padx=(10, 0))

        # Row 2: Two-column core layout (Sentiment Chart + Dataset Information Panel)
        mid_row = tk.Frame(container, bg=Theme.BG_WORKSPACE)
        mid_row.pack(fill="x", pady=(0, 18))
        mid_row.columnconfigure(0, weight=3, uniform="mid")
        mid_row.columnconfigure(1, weight=2, uniform="mid")

        # Graph #1 of 3: Sentiment Distribution Chart
        self.chart_card = SectionCard(
            mid_row,
            title="Sentiment Distribution",
            subtitle="Cleaned ReviewLens corpus balance",
        )
        self.chart_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.chart_holder = tk.Frame(self.chart_card.content, bg=Theme.WHITE, height=300)
        self.chart_holder.pack(fill="both", expand=True)
        self.chart_holder.pack_propagate(False)

        # Dataset Information Panel (Image 8 exact spec)
        self.info_card = SectionCard(
            mid_row,
            title="Dataset Information",
            subtitle="Active corpus summary",
        )
        self.info_card.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        self._info_labels = {}
        fields = [
            ("dataset_name", "Dataset Name"),
            ("records", "Number of Records"),
            ("positive", "Positive Reviews"),
            ("negative", "Negative Reviews"),
            ("duplicates", "Removed Duplicates"),
            ("missing", "Missing Records Handled"),
        ]
        for key, label in fields:
            row = tk.Frame(self.info_card.content, bg=Theme.WHITE, pady=7)
            row.pack(fill="x")
            tk.Label(
                row,
                text=label,
                bg=Theme.WHITE,
                fg=Theme.TEXT_SECONDARY,
                font=Theme.SMALL,
                anchor="w",
            ).pack(side="left")
            val_lbl = tk.Label(
                row,
                text="--",
                bg=Theme.WHITE,
                fg=Theme.TEXT_PRIMARY,
                font=Theme.SMALL_BOLD,
                anchor="e",
            )
            val_lbl.pack(side="right")
            self._info_labels[key] = val_lbl
            tk.Frame(self.info_card.content, bg=Theme.SURFACE_ALT, height=1).pack(fill="x")

        # Labelling note & Quick Links inside Dataset Information Card
        self.labelling_note = tk.Label(
            self.info_card.content,
            text=(
                "Labels mapped from ReviewLens polarity corpus (1 -> Negative, 2 -> Positive; "
                "derived from 1-2 vs 4-5 star ratings)."
            ),
            bg=Theme.SURFACE_SUBTLE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.MICRO,
            wraplength=280,
            justify="left",
            padx=10,
            pady=8,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
        )
        self.labelling_note.pack(fill="x", pady=(12, 12))

        btn_row = tk.Frame(self.info_card.content, bg=Theme.WHITE)
        btn_row.pack(fill="x", side="bottom")
        make_button(
            btn_row,
            "Open Review Analyzer",
            lambda: self._on_navigate("analyzer"),
            variant="primary",
            padx=12,
            pady=7,
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))
        make_button(
            btn_row,
            "Dataset Manager",
            lambda: self._on_navigate("dataset"),
            variant="secondary",
            padx=12,
            pady=7,
        ).pack(side="left", fill="x", expand=True, padx=(6, 0))

        # Row 3: Concise ML Workflow Strip
        workflow_card = SectionCard(
            container,
            title="Machine Learning Pipeline",
            subtitle="End-to-end architecture powering ReviewLens",
        )
        workflow_card.pack(fill="x")

        steps_grid = tk.Frame(workflow_card.content, bg=Theme.WHITE)
        steps_grid.pack(fill="x")
        for idx in range(4):
            steps_grid.columnconfigure(idx, weight=1, uniform="wf")

        stages = [
            ("01  DATASET ACQUISITION", "Genuine labelled review corpus stored in dataset/."),
            ("02  PREPROCESSING", "Missing values handled, duplicates removed, text normalized."),
            ("03  TF-IDF + LOGREG", "80/20 stratified split trained on unigrams & bigrams."),
            ("04  REAL INFERENCE", "Saved Joblib pipeline loaded for live & batch predictions."),
        ]
        for idx, (head, desc) in enumerate(stages):
            box = tk.Frame(
                steps_grid,
                bg=Theme.SURFACE_SUBTLE,
                padx=12,
                pady=10,
                highlightthickness=1,
                highlightbackground=Theme.BORDER,
            )
            box.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            tk.Label(
                box,
                text=head,
                bg=Theme.SURFACE_SUBTLE,
                fg=Theme.TEXT_PRIMARY,
                font=Theme.SMALL_BOLD,
                anchor="w",
            ).pack(fill="x")
            tk.Label(
                box,
                text=desc,
                bg=Theme.SURFACE_SUBTLE,
                fg=Theme.TEXT_SECONDARY,
                font=Theme.MICRO,
                wraplength=175,
                justify="left",
                anchor="w",
            ).pack(fill="x", pady=(4, 0))

    def refresh(self, metrics: Optional[dict], model_loaded: bool) -> None:
        """Update overview KPIs, chart, and Dataset Info panel from real metrics."""
        if not metrics:
            self.kpi_total.set_data("--", "Run training or load dataset")
            self.kpi_pos.set_data("--", "--")
            self.kpi_neg.set_data("--", "--")
            self.kpi_acc.set_data("Not Trained", "Train model in Performance tab")
            self._draw_distribution_chart(0, 0)
            return

        ds = metrics.get("dataset", {})
        m = metrics.get("metrics", {})
        split = metrics.get("split", {})

        total = int(ds.get("cleaned_rows", 0))
        orig = int(ds.get("original_rows", total))
        pos = int(ds.get("positive_count", 0))
        neg = int(ds.get("negative_count", 0))
        dups = int(ds.get("removed_duplicates", 0))
        missing = int(ds.get("missing_records_handled", 0))

        pos_pct = (pos / total * 100.0) if total else 0.0
        neg_pct = (neg / total * 100.0) if total else 0.0

        self.kpi_total.set_data(f"{total:,}", f"From {orig:,} raw records")
        self.kpi_pos.set_data(f"{pos:,}", f"{pos_pct:.1f}% of cleaned corpus")
        self.kpi_neg.set_data(f"{neg:,}", f"{neg_pct:.1f}% of cleaned corpus")

        acc = m.get("accuracy", 0.0) * 100.0
        f1 = m.get("f1_score", 0.0) * 100.0
        status_word = "Loaded" if model_loaded else "Saved"
        self.kpi_acc.set_data(
            f"{acc:.2f}%",
            f"F1 {f1:.2f}%  ·  {status_word} ({split.get('test_samples', 0):,} test)",
        )

        self._info_labels["dataset_name"].configure(text=ds.get("dataset_name", "reviewlens_reviews.csv"))
        self._info_labels["records"].configure(text=f"{total:,}")
        self._info_labels["positive"].configure(text=f"{pos:,} ({pos_pct:.1f}%)")
        self._info_labels["negative"].configure(text=f"{neg:,} ({neg_pct:.1f}%)")
        self._info_labels["duplicates"].configure(text=f"{dups:,}")
        self._info_labels["missing"].configure(text=f"{missing:,}")

        self._draw_distribution_chart(pos, neg)

    def _draw_distribution_chart(self, pos: int, neg: int) -> None:
        if self._canvas_widget is not None:
            self._canvas_widget.get_tk_widget().destroy()
            self._canvas_widget = None

        fig = Figure(figsize=(4.8, 2.8), dpi=100, facecolor=Theme.WHITE)
        ax = fig.add_subplot(111)
        ax.set_facecolor(Theme.WHITE)

        categories = ["Positive", "Negative"]
        counts = [pos, neg]
        total = max(pos + neg, 1)

        bars = ax.bar(
            categories,
            counts,
            color=[Theme.CHART_POS, Theme.CHART_NEG],
            width=0.45,
            edgecolor=Theme.BLACK,
            linewidth=0.8,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(Theme.BORDER)
        ax.spines["bottom"].set_color(Theme.BORDER_DARK)
        ax.tick_params(colors=Theme.TEXT_PRIMARY, labelsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, color=Theme.BORDER)
        ax.set_axisbelow(True)
        ax.set_ylabel("Number of Reviews", color=Theme.TEXT_SECONDARY, fontsize=9)

        max_val = max(counts) if max(counts) > 0 else 10
        ax.set_ylim(0, max_val * 1.22)

        for bar, val in zip(bars, counts):
            pct = (val / total * 100.0) if (pos + neg) > 0 else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_val * 0.03,
                f"{val:,} ({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=Theme.TEXT_PRIMARY,
            )

        fig.tight_layout(pad=1.6)
        self._canvas_widget = FigureCanvasTkAgg(fig, master=self.chart_holder)
        self._canvas_widget.draw()
        self._canvas_widget.get_tk_widget().pack(fill="both", expand=True)
