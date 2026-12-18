"""Clean monochrome Settings & Project Info modal dialog for ReviewLens."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from typing import Optional

from ml.acquire_dataset import (
    DEFAULT_DATASET_PATH,
    LABELLING_ASSUMPTIONS_DOC,
    LABELLING_METHOD_DOC,
)
from ml.train_model import DEFAULT_MODEL_PATH
from ui.theme import Theme
from ui.widgets import make_button


class SettingsDialog(tk.Toplevel):
    """Modal window displaying active paths, ML settings, and labelling assumptions."""

    def __init__(self, parent: tk.Tk, metrics: Optional[dict] = None) -> None:
        super().__init__(parent)
        self.title("ReviewLens — Settings & Model Info")
        self.configure(bg=Theme.WHITE)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        w, h = 640, 540
        px = parent.winfo_rootx() + max((parent.winfo_width() - w) // 2, 20)
        py = parent.winfo_rooty() + max((parent.winfo_height() - h) // 2, 20)
        self.geometry(f"{w}x{h}+{px}+{py}")

        # Black Header
        header = tk.Frame(self, bg=Theme.BLACK, padx=20, pady=14)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Settings & System Information",
            bg=Theme.BLACK,
            fg=Theme.WHITE,
            font=Theme.H3,
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Active paths, scikit-learn pipeline parameters, and dataset labelling notes",
            bg=Theme.BLACK,
            fg=Theme.TEXT_MUTED_ON_BLACK,
            font=Theme.SMALL,
        ).pack(anchor="w", pady=(2, 0))

        body = tk.Frame(self, bg=Theme.WHITE, padx=20, pady=16)
        body.pack(fill="both", expand=True)

        hp = (metrics or {}).get("hyperparameters", {})
        split = (metrics or {}).get("split", {})

        rows = [
            ("Active Dataset Path", str(DEFAULT_DATASET_PATH)),
            ("Trained Model Artifact", str(DEFAULT_MODEL_PATH)),
            (
                "Train / Test Split",
                f"{int(split.get('train_ratio', 0.8)*100)}% Train / {int(split.get('test_ratio', 0.2)*100)}% Test (Stratified)",
            ),
            (
                "TF-IDF Vectorizer",
                f"max_features={hp.get('tfidf_max_features', 50000):,}, ngram_range={tuple(hp.get('tfidf_ngram_range', [1, 2]))}, min_df={hp.get('tfidf_min_df', 3)}",
            ),
            (
                "Logistic Regression",
                f"C={hp.get('logreg_C', 1.5)}, max_iter={hp.get('logreg_max_iter', 1000)}, vocab={hp.get('vocab_size', '--'):,}"
                if isinstance(hp.get("vocab_size"), int)
                else f"C={hp.get('logreg_C', 1.5)}, max_iter={hp.get('logreg_max_iter', 1000)}",
            ),
        ]

        info_box = tk.Frame(
            body,
            bg=Theme.SURFACE_SUBTLE,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            padx=14,
            pady=12,
        )
        info_box.pack(fill="x", pady=(0, 14))

        for label, val in rows:
            row = tk.Frame(info_box, bg=Theme.SURFACE_SUBTLE)
            row.pack(fill="x", pady=4)
            tk.Label(
                row,
                text=label,
                bg=Theme.SURFACE_SUBTLE,
                fg=Theme.TEXT_SECONDARY,
                font=Theme.SMALL_BOLD,
                width=22,
                anchor="w",
            ).pack(side="left")
            tk.Label(
                row,
                text=val,
                bg=Theme.SURFACE_SUBTLE,
                fg=Theme.TEXT_PRIMARY,
                font=Theme.SMALL,
                anchor="w",
                wraplength=390,
                justify="left",
            ).pack(side="left", fill="x", expand=True)

        # Labelling methodology & assumptions box
        tk.Label(
            body,
            text="Dataset Labelling Method & Assumptions",
            bg=Theme.WHITE,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.BODY_BOLD,
            anchor="w",
        ).pack(fill="x", pady=(4, 4))

        notes = tk.Text(
            body,
            height=9,
            wrap="word",
            bg=Theme.SURFACE_SUBTLE,
            fg=Theme.TEXT_PRIMARY,
            font=Theme.SMALL,
            relief="flat",
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            padx=12,
            pady=10,
        )
        notes.insert("1.0", f"{LABELLING_METHOD_DOC}\n\n{LABELLING_ASSUMPTIONS_DOC}")
        notes.configure(state="disabled")
        notes.pack(fill="both", expand=True)

        # Black Footer
        footer = tk.Frame(self, bg=Theme.BLACK, padx=20, pady=12)
        footer.pack(fill="x", side="bottom")
        tk.Label(
            footer,
            text=f"Dataset exists: {'Yes' if Path(DEFAULT_DATASET_PATH).is_file() else 'No'}  ·  Model exists: {'Yes' if Path(DEFAULT_MODEL_PATH).is_file() else 'No'}",
            bg=Theme.BLACK,
            fg=Theme.TEXT_MUTED_ON_BLACK,
            font=Theme.MICRO,
        ).pack(side="left")
        make_button(footer, "Close", self.destroy, variant="on_black", padx=16, pady=5).pack(
            side="right"
        )
