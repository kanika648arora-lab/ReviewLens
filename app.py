"""Main desktop entry point for ReviewLens — Sentiment Intelligence."""

from __future__ import annotations

import ctypes
import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from typing import Dict, Optional

from ml.acquire_dataset import DEFAULT_DATASET_PATH
from ml.predictor import SentimentPredictor
from ml.preprocessing import CleaningReport
from ml.train_model import DEFAULT_MODEL_PATH, load_saved_metrics
from ui.dialogs import SettingsDialog
from ui.theme import Theme, apply_ttk_styles
from ui.views_analyzer import ReviewAnalyzerView
from ui.views_dataset import DatasetManagerView
from ui.views_overview import OverviewView
from ui.views_performance import ModelPerformanceView
from ui.widgets import BlackFooterBar, BlackHeaderBar, BlackSidebar


SECTION_META = {
    "overview": (
        "Overview",
        "Summary metrics, corpus sentiment distribution, and dataset information",
    ),
    "analyzer": (
        "Review Analyzer",
        "Classify individual reviews or run bulk CSV sentiment predictions",
    ),
    "dataset": (
        "Dataset Manager",
        "Load, inspect, deduplicate, and clean review datasets prior to training",
    ),
    "performance": (
        "Model Performance",
        "80/20 hold-out evaluation metrics, confusion matrix, and model retraining",
    ),
}


class ReviewLensApp(tk.Tk):
    """Root application window orchestrating the 4 ReviewLens modules."""

    def __init__(self) -> None:
        super().__init__()
        self.title("ReviewLens — Sentiment Intelligence")
        self.configure(bg=Theme.BG_WORKSPACE)
        self.minsize(1100, 700)
        self._center_window(1280, 820)

        apply_ttk_styles(self)

        # Core ML state
        self.predictor = SentimentPredictor(DEFAULT_MODEL_PATH)
        self.metrics: Optional[dict] = load_saved_metrics()

        # Root Layout: Black Sidebar (left) + Right Column (Black Header + White Workspace + Black Footer)
        self.sidebar = BlackSidebar(
            self,
            on_navigate=self.navigate_to,
            on_open_settings=self._open_settings,
            width=265,
        )
        self.sidebar.pack(side="left", fill="y")

        right_shell = tk.Frame(self, bg=Theme.BG_WORKSPACE)
        right_shell.pack(side="left", fill="both", expand=True)

        self.header = BlackHeaderBar(
            right_shell,
            on_quick_analyze=lambda: self.navigate_to("analyzer"),
        )
        self.header.pack(side="top", fill="x")

        self.footer = BlackFooterBar(right_shell)
        self.footer.pack(side="bottom", fill="x")

        self.workspace = tk.Frame(right_shell, bg=Theme.BG_WORKSPACE)
        self.workspace.pack(side="top", fill="both", expand=True)

        # Instantiate 4 Views
        self.views: Dict[str, tk.Frame] = {
            "overview": OverviewView(
                self.workspace,
                on_navigate=self.navigate_to,
            ),
            "analyzer": ReviewAnalyzerView(
                self.workspace,
                predictor=self.predictor,
                on_status_change=self._set_footer_status,
            ),
            "dataset": DatasetManagerView(
                self.workspace,
                on_status_change=self._set_footer_status,
                on_dataset_cleaned=self._on_dataset_cleaned,
            ),
            "performance": ModelPerformanceView(
                self.workspace,
                get_dataset_path=lambda: self.views["dataset"].active_dataset_path,
                on_model_trained=self._on_model_trained,
                on_status_change=self._set_footer_status,
            ),
        }

        self._active_view_key: Optional[str] = None
        self.navigate_to("overview")
        self._sync_status_chrome()
        self._refresh_views()

        # Load default dataset inspection cleanly after first paint
        self.after(120, self._initial_dataset_load)

    def _center_window(self, width: int, height: int) -> None:
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w = min(width, max(sw - 60, 1080))
        h = min(height, max(sh - 80, 680))
        x = max((sw - w) // 2, 0)
        y = max((sh - h) // 2, 0)
        self.geometry(f"{w}x{h}+{x}+{y}")

    def navigate_to(self, key: str) -> None:
        if key not in self.views:
            return
        if self._active_view_key == key:
            return
        if self._active_view_key is not None:
            self.views[self._active_view_key].pack_forget()
        self._active_view_key = key
        self.views[key].pack(fill="both", expand=True)
        self.sidebar.set_active(key)
        title, subtitle = SECTION_META[key]
        self.header.set_section(title, subtitle)

    def _initial_dataset_load(self) -> None:
        if DEFAULT_DATASET_PATH.is_file():
            self.views["dataset"].load_default_dataset()

    def _on_dataset_cleaned(self, _path: Path, report: CleaningReport) -> None:
        self._set_footer_status(
            f"Dataset: {report.dataset_name} ({report.cleaned_rows:,} cleaned)  ·  "
            f"Model: {'Loaded' if self.predictor.is_loaded else 'Not Trained'}"
        )

    def _on_model_trained(self, pipeline, payload: dict) -> None:
        self.predictor.set_pipeline(pipeline)
        self.metrics = payload
        self._sync_status_chrome()
        self._refresh_views()

    def _refresh_views(self) -> None:
        self.views["overview"].refresh(self.metrics, self.predictor.is_loaded)
        self.views["performance"].refresh(self.metrics)

    def _sync_status_chrome(self) -> None:
        if self.predictor.is_loaded and self.metrics:
            acc = self.metrics.get("metrics", {}).get("accuracy", 0.0) * 100.0
            self.header.set_model_status(f"● Model Ready ({acc:.2f}% Acc)")
            ds_name = self.metrics.get("dataset", {}).get("dataset_name", "reviewlens_reviews.csv")
            ds_rows = self.metrics.get("dataset", {}).get("cleaned_rows", 0)
            self.footer.set_status(
                f"Dataset: {ds_name} ({ds_rows:,} rows)  ·  Saved: models/sentiment_model.pkl"
            )
        elif self.predictor.is_loaded:
            self.header.set_model_status("● Model Loaded")
            self.footer.set_status("Saved: models/sentiment_model.pkl")
        else:
            self.header.set_model_status("● Model Not Trained")
            self.footer.set_status("No trained model loaded — train in Model Performance")

    def _set_footer_status(self, message: str) -> None:
        self.footer.set_status(message)

    def _open_settings(self) -> None:
        SettingsDialog(self, self.metrics)


def _enable_high_dpi() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def main() -> None:
    _enable_high_dpi()
    app = ReviewLensApp()
    if not app.predictor.is_loaded:
        messagebox.showinfo(
            "Model Not Found",
            "models/sentiment_model.pkl was not found.\n"
            "Open 'Model Performance' and click 'Retrain Model (80/20 Split)' to train and save the classifier.",
        )
    app.mainloop()


if __name__ == "__main__":
    main()
