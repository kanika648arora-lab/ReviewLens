"""Section 04: Model Performance view (Metrics KPIs, Confusion Matrix, Metrics Bar Chart)."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Callable, Optional

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ml.acquire_dataset import DEFAULT_DATASET_PATH
from ml.train_model import train_and_evaluate
from ui.theme import Theme
from ui.widgets import KPICard, ScrollablePage, SectionCard, make_button


class ModelPerformanceView(ScrollablePage):
    """Training controls, evaluation metrics, confusion matrix, and classification report."""

    def __init__(
        self,
        parent: tk.Widget,
        get_dataset_path: Callable[[], Path],
        on_model_trained: Callable[[object, dict], None],
        on_status_change: Callable[[str], None],
    ) -> None:
        super().__init__(parent)
        self._get_dataset_path = get_dataset_path
        self._on_model_trained = on_model_trained
        self._on_status_change = on_status_change

        self._cm_canvas: Optional[FigureCanvasTkAgg] = None
        self._bar_canvas: Optional[FigureCanvasTkAgg] = None

        container = tk.Frame(self.body, bg=Theme.BG_WORKSPACE, padx=24, pady=20)
        container.pack(fill="both", expand=True)

        # Training Control Card
        ctrl_card = SectionCard(
            container,
            title="Model Training & Persistence",
            subtitle="TF-IDF Vectorizer + Logistic Regression (80/20 Split)",
        )
        ctrl_card.pack(fill="x", pady=(0, 16))

        ctrl_row = tk.Frame(ctrl_card.content, bg=Theme.WHITE)
        ctrl_row.pack(fill="x")

        self.train_status_lbl = tk.Label(
            ctrl_row,
            text="Model Ready · Saved at models/sentiment_model.pkl",
            bg=Theme.WHITE,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.BODY_BOLD,
            anchor="w",
        )
        self.train_status_lbl.pack(side="left", fill="x", expand=True)

        self.retrain_btn = make_button(
            ctrl_row,
            "Retrain Model (80/20 Split)",
            self._start_retrain,
            variant="primary",
            padx=18,
            pady=8,
        )
        self.retrain_btn.pack(side="right")

        self.train_sub_lbl = tk.Label(
            ctrl_card.content,
            text="Evaluated on a stratified 20% hold-out test set.",
            bg=Theme.WHITE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.SMALL,
            anchor="w",
        )
        self.train_sub_lbl.pack(fill="x", pady=(6, 0))

        # 4 Evaluation KPI Cards
        kpi_row = tk.Frame(container, bg=Theme.BG_WORKSPACE)
        kpi_row.pack(fill="x", pady=(0, 16))
        for col in range(4):
            kpi_row.columnconfigure(col, weight=1, uniform="pkpi")

        self.kpi_acc = KPICard(kpi_row, "Accuracy", "--", "Overall test accuracy")
        self.kpi_acc.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        self.kpi_prec = KPICard(kpi_row, "Precision", "--", "Positive class precision")
        self.kpi_prec.grid(row=0, column=1, sticky="nsew", padx=5)

        self.kpi_rec = KPICard(kpi_row, "Recall", "--", "Positive class recall")
        self.kpi_rec.grid(row=0, column=2, sticky="nsew", padx=5)

        self.kpi_f1 = KPICard(kpi_row, "F1-Score", "--", "Harmonic mean (Pos)")
        self.kpi_f1.grid(row=0, column=3, sticky="nsew", padx=(10, 0))

        # 2 Necessary Charts Side-by-Side (Graphs #2 and #3 of 3 total)
        charts_row = tk.Frame(container, bg=Theme.BG_WORKSPACE)
        charts_row.pack(fill="x", pady=(0, 16))
        charts_row.columnconfigure(0, weight=1, uniform="pcharts")
        charts_row.columnconfigure(1, weight=1, uniform="pcharts")

        cm_card = SectionCard(
            charts_row,
            title="Confusion Matrix",
            subtitle="20% hold-out test set predictions",
        )
        cm_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.cm_holder = tk.Frame(cm_card.content, bg=Theme.WHITE, height=300)
        self.cm_holder.pack(fill="both", expand=True)
        self.cm_holder.pack_propagate(False)

        bar_card = SectionCard(
            charts_row,
            title="Evaluation Metrics Comparison",
            subtitle="Classification benchmark scores (%)",
        )
        bar_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.bar_holder = tk.Frame(bar_card.content, bg=Theme.WHITE, height=300)
        self.bar_holder.pack(fill="both", expand=True)
        self.bar_holder.pack_propagate(False)

        # Bottom Two-Column Summary: Pipeline Parameters + Classification Report
        bottom_row = tk.Frame(container, bg=Theme.BG_WORKSPACE)
        bottom_row.pack(fill="x")
        bottom_row.columnconfigure(0, weight=1, uniform="pbot")
        bottom_row.columnconfigure(1, weight=1, uniform="pbot")

        cfg_card = SectionCard(
            bottom_row,
            title="Pipeline & Split Configuration",
            subtitle="Scikit-learn hyperparameters",
        )
        cfg_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self._cfg_labels = {}
        cfg_fields = [
            ("split", "Train / Test Split"),
            ("samples", "Train / Test Samples"),
            ("vocab", "TF-IDF Vocabulary Size"),
            ("ngrams", "N-Gram Range & Min DF"),
            ("logreg", "Classifier Regularization"),
            ("artifact", "Model Artifact & Size"),
        ]
        for key, label in cfg_fields:
            r = tk.Frame(cfg_card.content, bg=Theme.WHITE, pady=5)
            r.pack(fill="x")
            tk.Label(r, text=label, bg=Theme.WHITE, fg=Theme.TEXT_SECONDARY, font=Theme.SMALL).pack(
                side="left"
            )
            lbl = tk.Label(r, text="--", bg=Theme.WHITE, fg=Theme.TEXT_PRIMARY, font=Theme.SMALL_BOLD)
            lbl.pack(side="right")
            self._cfg_labels[key] = lbl
            tk.Frame(cfg_card.content, bg=Theme.SURFACE_ALT, height=1).pack(fill="x")

        rep_card = SectionCard(
            bottom_row,
            title="Classification Report",
            subtitle="Per-class test breakdown",
        )
        rep_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        rcols = ("label", "precision", "recall", "f1", "support")
        self.report_tree = ttk.Treeview(
            rep_card.content,
            columns=rcols,
            show="headings",
            height=5,
            style="ReviewLens.Treeview",
        )
        self.report_tree.heading("label", text="Class / Avg")
        self.report_tree.heading("precision", text="Precision")
        self.report_tree.heading("recall", text="Recall")
        self.report_tree.heading("f1", text="F1-Score")
        self.report_tree.heading("support", text="Support")
        self.report_tree.column("label", width=105, anchor="w")
        self.report_tree.column("precision", width=72, anchor="center")
        self.report_tree.column("recall", width=72, anchor="center")
        self.report_tree.column("f1", width=72, anchor="center")
        self.report_tree.column("support", width=75, anchor="center")
        self.report_tree.pack(fill="both", expand=True)

    def refresh(self, metrics: Optional[dict]) -> None:
        if not metrics:
            self.train_status_lbl.configure(text="Model not trained yet.")
            return

        m = metrics.get("metrics", {})
        split = metrics.get("split", {})
        hp = metrics.get("hyperparameters", {})
        cm = metrics.get("confusion_matrix", {}).get("matrix", [[0, 0], [0, 0]])
        cls_rep = metrics.get("classification_report", {})

        self.train_status_lbl.configure(
            text=f"{metrics.get('model_name', 'TF-IDF + Logistic Regression')}  ·  Ready"
        )
        self.train_sub_lbl.configure(
            text=(
                f"Last trained: {metrics.get('trained_at_utc', '--')}  ·  "
                f"Duration: {metrics.get('training_duration_sec', '--')}s  ·  "
                f"Saved: {metrics.get('model_path', 'models/sentiment_model.pkl')}"
            )
        )

        acc = m.get("accuracy", 0.0) * 100.0
        prec = m.get("precision", 0.0) * 100.0
        rec = m.get("recall", 0.0) * 100.0
        f1 = m.get("f1_score", 0.0) * 100.0

        self.kpi_acc.set_data(f"{acc:.2f}%", f"{split.get('test_samples', 0):,} test reviews")
        self.kpi_prec.set_data(f"{prec:.2f}%", "Positive prediction accuracy")
        self.kpi_rec.set_data(f"{rec:.2f}%", "Positive capture rate")
        self.kpi_f1.set_data(f"{f1:.2f}%", "Balanced precision & recall")

        self._cfg_labels["split"].configure(
            text=f"{int(split.get('train_ratio', 0.8)*100)}% Train / {int(split.get('test_ratio', 0.2)*100)}% Test (Stratified)"
        )
        self._cfg_labels["samples"].configure(
            text=f"{split.get('train_samples', 0):,} train / {split.get('test_samples', 0):,} test"
        )
        self._cfg_labels["vocab"].configure(text=f"{hp.get('vocab_size', 0):,} features")
        self._cfg_labels["ngrams"].configure(
            text=f"{tuple(hp.get('tfidf_ngram_range', [1, 2]))}, min_df={hp.get('tfidf_min_df', 3)}"
        )
        self._cfg_labels["logreg"].configure(
            text=f"C={hp.get('logreg_C', 1.5)}, max_iter={hp.get('logreg_max_iter', 1000)}"
        )
        self._cfg_labels["artifact"].configure(
            text=f"{metrics.get('model_path', 'models/sentiment_model.pkl')} ({metrics.get('model_size_mb', '--')} MB)"
        )

        for item in self.report_tree.get_children():
            self.report_tree.delete(item)
        for key, display in (
            ("Negative", "Negative"),
            ("Positive", "Positive"),
            ("macro avg", "Macro Avg"),
            ("weighted avg", "Weighted Avg"),
        ):
            row = cls_rep.get(key)
            if isinstance(row, dict):
                self.report_tree.insert(
                    "",
                    "end",
                    values=(
                        display,
                        f"{row.get('precision', 0)*100:.2f}%",
                        f"{row.get('recall', 0)*100:.2f}%",
                        f"{row.get('f1-score', 0)*100:.2f}%",
                        f"{int(row.get('support', 0)):,}",
                    ),
                )

        self._draw_confusion_matrix(cm)
        self._draw_metrics_chart(acc, prec, rec, f1)

    def _draw_confusion_matrix(self, matrix: list) -> None:
        if self._cm_canvas is not None:
            self._cm_canvas.get_tk_widget().destroy()
            self._cm_canvas = None

        cm_arr = np.array(matrix, dtype=float)
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        pct_arr = np.divide(cm_arr, np.where(row_sums == 0, 1, row_sums)) * 100.0

        fig = Figure(figsize=(4.0, 2.8), dpi=100, facecolor=Theme.WHITE)
        ax = fig.add_subplot(111)
        ax.imshow(pct_arr, cmap="Greys", vmin=0, vmax=100, aspect="auto")

        labels = ["Negative", "Positive"]
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=9, fontweight="bold", color=Theme.TEXT_PRIMARY)
        ax.set_yticklabels(labels, fontsize=9, fontweight="bold", color=Theme.TEXT_PRIMARY)
        ax.set_xlabel("Predicted Sentiment", fontsize=9, color=Theme.TEXT_SECONDARY, labelpad=6)
        ax.set_ylabel("Actual Sentiment", fontsize=9, color=Theme.TEXT_SECONDARY, labelpad=6)

        for i in range(2):
            for j in range(2):
                val = int(cm_arr[i, j])
                pct = pct_arr[i, j]
                txt_color = Theme.WHITE if pct >= 52.0 else Theme.TEXT_PRIMARY
                ax.text(
                    j,
                    i,
                    f"{val:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=10,
                    fontweight="bold",
                )

        for spine in ax.spines.values():
            spine.set_edgecolor(Theme.BORDER_DARK)
            spine.set_linewidth(0.8)

        fig.tight_layout(pad=1.5)
        self._cm_canvas = FigureCanvasTkAgg(fig, master=self.cm_holder)
        self._cm_canvas.draw()
        self._cm_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _draw_metrics_chart(self, acc: float, prec: float, rec: float, f1: float) -> None:
        if self._bar_canvas is not None:
            self._bar_canvas.get_tk_widget().destroy()
            self._bar_canvas = None

        fig = Figure(figsize=(4.0, 2.8), dpi=100, facecolor=Theme.WHITE)
        ax = fig.add_subplot(111)
        ax.set_facecolor(Theme.WHITE)

        names = ["Accuracy", "Precision", "Recall", "F1-Score"]
        vals = [acc, prec, rec, f1]
        colors = [Theme.BLACK, "#3F3F46", "#52525B", Theme.BLACK]

        bars = ax.bar(names, vals, color=colors, width=0.5, edgecolor=Theme.BLACK, linewidth=0.8)
        ax.set_ylim(0, 108)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(Theme.BORDER)
        ax.spines["bottom"].set_color(Theme.BORDER_DARK)
        ax.tick_params(colors=Theme.TEXT_PRIMARY, labelsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5, color=Theme.BORDER)
        ax.set_axisbelow(True)
        ax.set_ylabel("Score (%)", fontsize=9, color=Theme.TEXT_SECONDARY)

        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.8,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=Theme.TEXT_PRIMARY,
            )

        fig.tight_layout(pad=1.5)
        self._bar_canvas = FigureCanvasTkAgg(fig, master=self.bar_holder)
        self._bar_canvas.draw()
        self._bar_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _start_retrain(self) -> None:
        ds_path = self._get_dataset_path()
        if not ds_path.is_file():
            ds_path = DEFAULT_DATASET_PATH
        if not ds_path.is_file():
            messagebox.showerror(
                "Dataset Missing",
                "No dataset available to train on. Load a dataset in Dataset Manager first.",
            )
            return

        self.retrain_btn.configure(state="disabled", text="Training Model...")
        self.train_status_lbl.configure(text="Training TF-IDF + Logistic Regression in progress...")
        self._on_status_change("Training TF-IDF + Logistic Regression model (80/20 split)...")

        def progress_cb(msg: str) -> None:
            self.post_to_ui(lambda m=msg: self._on_status_change(m))

        def worker() -> None:
            try:
                pipeline, payload, _ = train_and_evaluate(
                    dataset_path=ds_path,
                    progress_callback=progress_cb,
                )
                self.post_to_ui(lambda: self._on_train_finished(pipeline, payload))
            except Exception as exc:
                self.post_to_ui(lambda e=exc: self._on_train_failed(str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_train_finished(self, pipeline, payload: dict) -> None:
        self.retrain_btn.configure(state="normal", text="Retrain Model (80/20 Split)")
        self._on_model_trained(pipeline, payload)
        self.refresh(payload)
        acc = payload["metrics"]["accuracy"] * 100.0
        self._on_status_change(
            f"Retraining complete — Accuracy {acc:.2f}%, saved models/sentiment_model.pkl"
        )

    def _on_train_failed(self, err_msg: str) -> None:
        self.retrain_btn.configure(state="normal", text="Retrain Model (80/20 Split)")
        self.train_status_lbl.configure(text="Training failed — check dataset format.")
        self._on_status_change("Model training failed.")
        messagebox.showerror("Training Error", err_msg)
