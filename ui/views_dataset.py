"""Section 03: Dataset Manager view (Upload, Inspect, Clean, Before-vs-After, Preview)."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

import pandas as pd

from ml.acquire_dataset import (
    DEFAULT_DATASET_PATH,
    LABELLING_ASSUMPTIONS_DOC,
    LABELLING_METHOD_DOC,
)
from ml.preprocessing import CleaningReport, DatasetValidationError, load_and_clean_dataset
from ui.theme import Theme
from ui.widgets import (
    MonochromeProgressBar,
    ScrollablePage,
    SectionCard,
    apply_button_variant,
    make_button,
)


class DatasetManagerView(ScrollablePage):
    """Dataset upload, inspection, preprocessing, and validation workspace."""

    def __init__(
        self,
        parent: tk.Widget,
        on_status_change: Callable[[str], None],
        on_dataset_cleaned: Optional[Callable[[Path, CleaningReport], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.on_status_change = on_status_change
        self.on_dataset_cleaned = on_dataset_cleaned

        self._active_path: Path = DEFAULT_DATASET_PATH
        self._raw_df: Optional[pd.DataFrame] = None
        self._cleaned_df: Optional[pd.DataFrame] = None
        self._report: Optional[CleaningReport] = None
        self._preview_mode = "cleaned"

        container = tk.Frame(self.body, bg=Theme.BG_WORKSPACE, padx=24, pady=20)
        container.pack(fill="both", expand=True)

        # 4-Step Pipeline Indicator (Image 7 inspired, Black & White)
        step_card = tk.Frame(
            container,
            bg=Theme.WHITE,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            padx=18,
            pady=12,
        )
        step_card.pack(fill="x", pady=(0, 16))
        for i in range(4):
            step_card.columnconfigure(i, weight=1, uniform="ds_step")

        self._step_badges = []
        steps = [
            ("1", "Load / Upload CSV"),
            ("2", "Inspect Schema"),
            ("3", "Clean & Deduplicate"),
            ("4", "Ready for Training"),
        ]
        for idx, (num, title) in enumerate(steps):
            cell = tk.Frame(step_card, bg=Theme.WHITE)
            cell.grid(row=0, column=idx, sticky="ew")
            badge = tk.Label(
                cell,
                text=num,
                bg=Theme.SURFACE_ALT,
                fg=Theme.TEXT_PRIMARY,
                font=Theme.SMALL_BOLD,
                width=3,
                pady=3,
                highlightthickness=1,
                highlightbackground=Theme.BORDER,
            )
            badge.pack(side="left", padx=(0, 8))
            lbl = tk.Label(
                cell,
                text=title,
                bg=Theme.WHITE,
                fg=Theme.TEXT_SECONDARY,
                font=Theme.SMALL_BOLD,
            )
            lbl.pack(side="left")
            self._step_badges.append((badge, lbl))

        # Action Controls Card
        ctrl_card = SectionCard(
            container,
            title="Dataset Controls",
            subtitle="Load default ReviewLens dataset or upload a custom labelled CSV",
        )
        ctrl_card.pack(fill="x", pady=(0, 16))

        btn_row = tk.Frame(ctrl_card.content, bg=Theme.WHITE)
        btn_row.pack(fill="x", pady=(0, 8))

        self.load_default_btn = make_button(
            btn_row,
            "Load Default ReviewLens Dataset",
            self.load_default_dataset,
            variant="primary",
            padx=16,
            pady=8,
        )
        self.load_default_btn.pack(side="left", padx=(0, 8))

        self.upload_btn = make_button(
            btn_row,
            "Upload Custom CSV",
            self._upload_custom_csv,
            variant="secondary",
            padx=14,
            pady=8,
        )
        self.upload_btn.pack(side="left", padx=(0, 8))

        self.reclean_btn = make_button(
            btn_row,
            "Re-run Cleaning",
            lambda: self._load_and_clean(self._active_path),
            variant="secondary",
            padx=14,
            pady=8,
        )
        self.reclean_btn.pack(side="left", padx=(0, 8))

        make_button(
            btn_row,
            "Export Cleaned CSV",
            self._export_cleaned_csv,
            variant="secondary",
            padx=14,
            pady=8,
        ).pack(side="right")

        self.dataset_path_lbl = tk.Label(
            ctrl_card.content,
            text="Dataset: Not loaded yet",
            bg=Theme.WHITE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.SMALL,
            anchor="w",
        )
        self.dataset_path_lbl.pack(fill="x")

        self.error_lbl = tk.Label(
            ctrl_card.content,
            text="",
            bg=Theme.BLACK,
            fg=Theme.WHITE,
            font=Theme.SMALL,
            anchor="w",
            wraplength=800,
            justify="left",
            padx=12,
            pady=8,
        )

        # Middle Two Cards: Before vs After + Operations Applied
        mid_row = tk.Frame(container, bg=Theme.BG_WORKSPACE)
        mid_row.pack(fill="x", pady=(0, 16))
        mid_row.columnconfigure(0, weight=1, uniform="ds_mid")
        mid_row.columnconfigure(1, weight=1, uniform="ds_mid")

        # Left: Before vs After Card (Image 7)
        bva_card = SectionCard(
            mid_row,
            title="Before vs After Cleaning",
            subtitle="Record counts & data hygiene",
        )
        bva_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        boxes = tk.Frame(bva_card.content, bg=Theme.WHITE)
        boxes.pack(fill="x", pady=(0, 14))
        boxes.columnconfigure(0, weight=1, uniform="bva")
        boxes.columnconfigure(1, weight=1, uniform="bva")

        orig_box = tk.Frame(
            boxes,
            bg=Theme.SURFACE_SUBTLE,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
            padx=14,
            pady=12,
        )
        orig_box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            orig_box, text="ORIGINAL ROWS", bg=Theme.SURFACE_SUBTLE, fg=Theme.TEXT_MUTED, font=Theme.MICRO
        ).pack()
        self.orig_rows_lbl = tk.Label(
            orig_box, text="--", bg=Theme.SURFACE_SUBTLE, fg=Theme.TEXT_PRIMARY, font=Theme.KPI_VALUE
        )
        self.orig_rows_lbl.pack(pady=(2, 0))

        clean_box = tk.Frame(
            boxes,
            bg=Theme.BLACK,
            padx=14,
            pady=12,
        )
        clean_box.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(
            clean_box, text="CLEANED ROWS", bg=Theme.BLACK, fg=Theme.TEXT_MUTED_ON_BLACK, font=Theme.MICRO
        ).pack()
        self.clean_rows_lbl = tk.Label(
            clean_box, text="--", bg=Theme.BLACK, fg=Theme.WHITE, font=Theme.KPI_VALUE
        )
        self.clean_rows_lbl.pack(pady=(2, 0))

        # Detail metrics + retention bar
        self._bva_stats = {}
        for key, label in (
            ("dups", "Duplicates Removed"),
            ("missing", "Missing Records Handled"),
            ("balance", "Positive / Negative Split"),
        ):
            r = tk.Frame(bva_card.content, bg=Theme.WHITE, pady=4)
            r.pack(fill="x")
            tk.Label(r, text=label, bg=Theme.WHITE, fg=Theme.TEXT_SECONDARY, font=Theme.SMALL).pack(
                side="left"
            )
            lbl = tk.Label(r, text="--", bg=Theme.WHITE, fg=Theme.TEXT_PRIMARY, font=Theme.SMALL_BOLD)
            lbl.pack(side="right")
            self._bva_stats[key] = lbl

        ret_hdr = tk.Frame(bva_card.content, bg=Theme.WHITE)
        ret_hdr.pack(fill="x", pady=(10, 4))
        tk.Label(
            ret_hdr, text="Retention Rate", bg=Theme.WHITE, fg=Theme.TEXT_SECONDARY, font=Theme.SMALL
        ).pack(side="left")
        self.retention_lbl = tk.Label(
            ret_hdr, text="--", bg=Theme.WHITE, fg=Theme.TEXT_PRIMARY, font=Theme.SMALL_BOLD
        )
        self.retention_lbl.pack(side="right")

        self.retention_bar = MonochromeProgressBar(bva_card.content, height=10)
        self.retention_bar.pack(fill="x")

        # Right: Operations Applied & Labelling Notes
        ops_card = SectionCard(
            mid_row,
            title="Operations Applied",
            subtitle="Preprocessing steps & label assumptions",
        )
        ops_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        self.ops_container = tk.Frame(ops_card.content, bg=Theme.WHITE)
        self.ops_container.pack(fill="x")

        tk.Label(
            ops_card.content,
            text=f"Labelling Note: {LABELLING_METHOD_DOC}\n{LABELLING_ASSUMPTIONS_DOC}",
            bg=Theme.SURFACE_SUBTLE,
            fg=Theme.TEXT_SECONDARY,
            font=Theme.MICRO,
            wraplength=350,
            justify="left",
            padx=10,
            pady=8,
            highlightthickness=1,
            highlightbackground=Theme.BORDER,
        ).pack(fill="x", pady=(10, 0), side="bottom")

        # Bottom Card: Dataset Preview Table
        preview_card = SectionCard(
            container,
            title="Dataset Preview",
            subtitle="First 200 records",
        )
        preview_card.pack(fill="both", expand=True)

        pbar = tk.Frame(preview_card.content, bg=Theme.WHITE)
        pbar.pack(fill="x", pady=(0, 8))

        self.cleaned_view_btn = make_button(
            pbar,
            "Cleaned View",
            lambda: self._set_preview_mode("cleaned"),
            variant="primary",
            padx=12,
            pady=5,
            font=Theme.MICRO,
        )
        self.cleaned_view_btn.pack(side="left", padx=(0, 6))

        self.raw_view_btn = make_button(
            pbar,
            "Raw View",
            lambda: self._set_preview_mode("raw"),
            variant="secondary",
            padx=12,
            pady=5,
            font=Theme.MICRO,
        )
        self.raw_view_btn.pack(side="left")

        self.preview_count_lbl = tk.Label(
            pbar, text="No rows loaded", bg=Theme.WHITE, fg=Theme.TEXT_MUTED, font=Theme.SMALL
        )
        self.preview_count_lbl.pack(side="right")

        pcols = ("idx", "sentiment", "title", "review_text")
        ptree_wrap = tk.Frame(preview_card.content, bg=Theme.WHITE)
        ptree_wrap.pack(fill="both", expand=True)

        self.preview_tree = ttk.Treeview(
            ptree_wrap,
            columns=pcols,
            show="headings",
            height=9,
            style="ReviewLens.Treeview",
        )
        self.preview_tree.heading("idx", text="#")
        self.preview_tree.heading("sentiment", text="Label / Sentiment")
        self.preview_tree.heading("title", text="Title")
        self.preview_tree.heading("review_text", text="Review Text")
        self.preview_tree.column("idx", width=50, anchor="center", stretch=False)
        self.preview_tree.column("sentiment", width=110, anchor="center", stretch=False)
        self.preview_tree.column("title", width=190, anchor="w")
        self.preview_tree.column("review_text", width=440, anchor="w")

        vsb = ttk.Scrollbar(
            ptree_wrap,
            orient="vertical",
            command=self.preview_tree.yview,
            style="ReviewLens.Vertical.TScrollbar",
        )
        self.preview_tree.configure(yscrollcommand=vsb.set)
        self.preview_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

    @property
    def active_dataset_path(self) -> Path:
        return self._active_path

    def _set_step_progress(self, completed_up_to: int) -> None:
        for idx, (badge, lbl) in enumerate(self._step_badges, start=1):
            if idx <= completed_up_to:
                badge.configure(bg=Theme.BLACK, fg=Theme.WHITE, highlightbackground=Theme.BLACK)
                lbl.configure(fg=Theme.TEXT_PRIMARY)
            else:
                badge.configure(bg=Theme.SURFACE_ALT, fg=Theme.TEXT_MUTED, highlightbackground=Theme.BORDER)
                lbl.configure(fg=Theme.TEXT_MUTED)

    def load_default_dataset(self) -> None:
        self._load_and_clean(DEFAULT_DATASET_PATH)

    def _upload_custom_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Labelled Dataset CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self._load_and_clean(Path(path))

    def _load_and_clean(self, path: Path) -> None:
        self.error_lbl.pack_forget()
        if not path.is_file():
            self.error_lbl.configure(text=f"Dataset file not found: {path}")
            self.error_lbl.pack(fill="x", pady=(8, 0))
            return

        self._active_path = path
        self.load_default_btn.configure(state="disabled")
        self.upload_btn.configure(state="disabled")
        self.reclean_btn.configure(state="disabled")
        self._set_step_progress(2)
        self.on_status_change(f"Loading and cleaning {path.name}...")

        def worker() -> None:
            try:
                raw_df, cleaned_df, report = load_and_clean_dataset(path)
                self.post_to_ui(lambda: self._on_clean_done(raw_df, cleaned_df, report))
            except DatasetValidationError as exc:
                self.post_to_ui(lambda e=exc: self._on_clean_error(str(e)))
            except Exception as exc:
                self.post_to_ui(lambda e=exc: self._on_clean_error(f"Unexpected error: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_clean_done(
        self, raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, report: CleaningReport
    ) -> None:
        self.load_default_btn.configure(state="normal")
        self.upload_btn.configure(state="normal")
        self.reclean_btn.configure(state="normal")

        self._raw_df = raw_df
        self._cleaned_df = cleaned_df
        self._report = report
        self._set_step_progress(4)

        size_mb = Path(report.dataset_path).stat().st_size / (1024 * 1024)
        self.dataset_path_lbl.configure(
            text=f"Active Dataset: {report.dataset_name} ({size_mb:.2f} MB)  ·  Columns: text='{report.text_column}', label='{report.label_column}'"
        )
        self.orig_rows_lbl.configure(text=f"{report.original_rows:,}")
        self.clean_rows_lbl.configure(text=f"{report.cleaned_rows:,}")
        self._bva_stats["dups"].configure(text=f"{report.removed_duplicates:,}")
        self._bva_stats["missing"].configure(text=f"{report.missing_records_handled:,}")
        self._bva_stats["balance"].configure(
            text=f"{report.positive_count:,} Pos / {report.negative_count:,} Neg"
        )

        retention = (
            (report.cleaned_rows / report.original_rows) if report.original_rows else 0.0
        )
        self.retention_lbl.configure(text=f"{retention * 100:.2f}%")
        self.retention_bar.set_progress(retention)

        for w in self.ops_container.winfo_children():
            w.destroy()
        for op in report.operations_applied:
            row = tk.Frame(
                self.ops_container,
                bg=Theme.SURFACE_SUBTLE,
                padx=10,
                pady=7,
                highlightthickness=1,
                highlightbackground=Theme.BORDER,
            )
            row.pack(fill="x", pady=3)
            tk.Label(
                row,
                text=f"✓ {op['step']}",
                bg=Theme.SURFACE_SUBTLE,
                fg=Theme.TEXT_PRIMARY,
                font=Theme.SMALL_BOLD,
                anchor="w",
            ).pack(fill="x")
            tk.Label(
                row,
                text=op["detail"],
                bg=Theme.SURFACE_SUBTLE,
                fg=Theme.TEXT_SECONDARY,
                font=Theme.MICRO,
                anchor="w",
            ).pack(fill="x")

        self._refresh_preview_tree()
        self.on_status_change(
            f"Cleaned {report.dataset_name}: {report.cleaned_rows:,} records ready"
        )
        if self.on_dataset_cleaned:
            self.on_dataset_cleaned(self._active_path, report)

    def _on_clean_error(self, msg: str) -> None:
        self.load_default_btn.configure(state="normal")
        self.upload_btn.configure(state="normal")
        self.reclean_btn.configure(state="normal")
        self._set_step_progress(1)
        self.error_lbl.configure(text=f"Dataset Validation Error: {msg}")
        self.error_lbl.pack(fill="x", pady=(8, 0))
        self.on_status_change("Dataset validation failed.")

    def _set_preview_mode(self, mode: str) -> None:
        self._preview_mode = mode
        if mode == "cleaned":
            apply_button_variant(self.cleaned_view_btn, "primary")
            apply_button_variant(self.raw_view_btn, "secondary")
        else:
            apply_button_variant(self.raw_view_btn, "primary")
            apply_button_variant(self.cleaned_view_btn, "secondary")
        self._refresh_preview_tree()

    def _refresh_preview_tree(self) -> None:
        for item in self.preview_tree.get_children():
            self.preview_tree.delete(item)

        if self._preview_mode == "cleaned" and self._cleaned_df is not None:
            df = self._cleaned_df.head(200)
            for idx, row in enumerate(df.itertuples(index=False), start=1):
                title_txt = str(getattr(row, "clean_title", ""))[:60]
                body_txt = str(getattr(row, "clean_text_body", ""))[:140]
                self.preview_tree.insert(
                    "", "end", values=(idx, row.sentiment, title_txt, body_txt)
                )
            self.preview_count_lbl.configure(
                text=f"Showing top {len(df):,} of {len(self._cleaned_df):,} cleaned records"
            )
        elif self._raw_df is not None and self._report is not None:
            df = self._raw_df.head(200)
            tcol = self._report.text_column
            lcol = self._report.label_column
            title_col = self._report.title_column
            for idx, (_, row) in enumerate(df.iterrows(), start=1):
                lbl_val = str(row[lcol])
                title_val = str(row[title_col])[:60] if title_col else ""
                body_val = str(row[tcol])[:140]
                self.preview_tree.insert(
                    "", "end", values=(idx, lbl_val, title_val, body_val)
                )
            self.preview_count_lbl.configure(
                text=f"Showing top {len(df):,} of {len(self._raw_df):,} raw records"
            )

    def _export_cleaned_csv(self) -> None:
        if self._cleaned_df is None or self._cleaned_df.empty:
            messagebox.showinfo("No Cleaned Data", "Load and clean a dataset first.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Export Cleaned Dataset CSV",
            defaultextension=".csv",
            initialfile="reviewlens_reviews_cleaned.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not save_path:
            return
        export_cols = ["sentiment", "clean_title", "clean_text_body"]
        out_df = self._cleaned_df[export_cols].rename(
            columns={"clean_title": "title", "clean_text_body": "review_text"}
        )
        out_df.to_csv(save_path, index=False, encoding="utf-8")
        self.on_status_change(f"Exported cleaned dataset to {Path(save_path).name}")
        messagebox.showinfo(
            "Export Successful",
            f"Saved {len(out_df):,} cleaned records to:\n{save_path}",
        )
