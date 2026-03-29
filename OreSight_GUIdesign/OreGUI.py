

import os
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Pillow is required for image preview:
# Install if needed: pip install pillow
from PIL import Image, ImageTk


class GeoTargetApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("AI Geological Target Recognition - Prototype")
        self.root.geometry("1200x700")
        self.root.minsize(900, 600)

        self.current_image_path = None
        self.current_image = None
        self.tk_image = None

        # "Dataset" variables
        self.imagery_type = tk.StringVar(value="Satellite")  # kept for export/status

        # "Analysis settings" variables (mineral dropdown removed)
        self.conf_var = tk.DoubleVar(value=0.75)
        self.tile_size = tk.StringVar(value="128 x 128")

        # Summary variables
        self.tiles_var = tk.StringVar(value="-")
        self.targets_var = tk.StringVar(value="-")
        self.time_var = tk.StringVar(value="-")

        # Status / running
        self.status_var = tk.StringVar(value="Idle. Ready.")
        self._analysis_running = False

        self._build_ui()
        self._log("Application started. Ready to load imagery.")

        # Re-render image on resize (nice quality-of-life)
        self.root.bind("<Configure>", self._on_resize)

    # ---------------- UI ---------------- #

    def _build_ui(self):
        # Top bar
        top_bar = ttk.Frame(self.root, padding=8)
        top_bar.pack(side=tk.TOP, fill=tk.X)

        title_lbl = ttk.Label(
            top_bar,
            text="AI-Powered Geological Target Recognition System",
            font=("Helvetica", 14, "bold"),
        )
        title_lbl.pack(side=tk.LEFT)

        btn_frame = ttk.Frame(top_bar)
        btn_frame.pack(side=tk.RIGHT)

        ttk.Button(btn_frame, text="Load Imagery", command=self.load_imagery).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Load Geological Data", command=self.load_geodata).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Run Analysis", command=self.run_analysis).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Export Results", command=self.export_results).pack(side=tk.LEFT, padx=4)

        # Middle area
        middle = ttk.Frame(self.root, padding=8)
        middle.pack(fill=tk.BOTH, expand=True)

        # LEFT
        left = ttk.Frame(middle)
        left.pack(side=tk.LEFT, fill=tk.Y)

        # Dataset group
        dataset_box = ttk.LabelFrame(left, text="Dataset", padding=8)
        dataset_box.pack(fill=tk.X, pady=4)

        ttk.Label(dataset_box, text="Imagery type:").pack(anchor="w")
        ttk.Label(dataset_box, textvariable=self.imagery_type, foreground="black").pack(anchor="w", pady=3)

        ttk.Label(dataset_box, text="Loaded imagery:").pack(anchor="w", pady=(8, 0))
        self.lbl_imagery = ttk.Label(dataset_box, text="None", foreground="grey")
        self.lbl_imagery.pack(anchor="w")

        ttk.Label(dataset_box, text="Loaded geological data:").pack(anchor="w", pady=(8, 0))
        self.lbl_geodata = ttk.Label(dataset_box, text="None", foreground="grey")
        self.lbl_geodata.pack(anchor="w")

        # Analysis Settings (mineral dropdown removed)
        settings_box = ttk.LabelFrame(left, text="Analysis Settings", padding=8)
        settings_box.pack(fill=tk.X, pady=4)

        ttk.Label(settings_box, text="Confidence threshold:").pack(anchor="w")
        scale = ttk.Scale(
            settings_box,
            from_=0.5,
            to=0.95,
            orient=tk.HORIZONTAL,
            variable=self.conf_var,
            command=lambda v: self._update_conf_label(),
        )
        scale.pack(fill=tk.X)
        self.conf_lbl = ttk.Label(settings_box, text=f"{self.conf_var.get():.2f}")
        self.conf_lbl.pack(anchor="e")

        ttk.Label(settings_box, text="Tile size:").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            settings_box,
            textvariable=self.tile_size,
            values=["64 x 64", "128 x 128", "256 x 256"],
            state="readonly",
        ).pack(fill=tk.X, pady=3)

        # Run status
        status_box = ttk.LabelFrame(left, text="Run Status", padding=8)
        status_box.pack(fill=tk.X, pady=4)

        ttk.Label(status_box, textvariable=self.status_var).pack(anchor="w")
        self.progress = ttk.Progressbar(status_box, mode="determinate", length=200, maximum=100)
        self.progress.pack(fill=tk.X, pady=(4, 0))

        # RIGHT
        right = ttk.Frame(middle)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))

        image_box = ttk.LabelFrame(right, text="Imagery & Target Map", padding=4)
        image_box.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(image_box, bg="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Bottom: Summary + Log
        bottom = ttk.Frame(right)
        bottom.pack(fill=tk.BOTH, expand=False, pady=(8, 0))

        summary_box = ttk.LabelFrame(bottom, text="Summary", padding=6)
        summary_box.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(summary_box, text="Tiles processed:").grid(row=0, column=0, sticky="w")
        ttk.Label(summary_box, textvariable=self.tiles_var).grid(row=0, column=1, sticky="e")
        ttk.Label(summary_box, text="Targets detected:").grid(row=1, column=0, sticky="w")
        ttk.Label(summary_box, textvariable=self.targets_var).grid(row=1, column=1, sticky="e")
        ttk.Label(summary_box, text="Processing time (s):").grid(row=2, column=0, sticky="w")
        ttk.Label(summary_box, textvariable=self.time_var).grid(row=2, column=1, sticky="e")

        log_box = ttk.LabelFrame(bottom, text="Run Log", padding=6)
        log_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))

        self.log = tk.Text(log_box, height=6, wrap=tk.WORD, state=tk.DISABLED)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(log_box, command=self.log.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log["yscrollcommand"] = scroll.set

    # ---------------- Helpers ---------------- #

    def _update_conf_label(self):
        self.conf_lbl.config(text=f"{self.conf_var.get():.2f}")

    def _log(self, msg: str):
        self.log.config(state=tk.NORMAL)
        self.log.insert(tk.END, f"{time.strftime('%H:%M:%S')}  {msg}\n")
        self.log.see(tk.END)
        self.log.config(state=tk.DISABLED)

    def _set_status(self, text: str):
        self.status_var.set(text)
        self._log(text)

    def _show_image(self, path: str):
        try:
            img = Image.open(path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not open image:\n{e}")
            self._log(f"Error loading image: {e}")
            return

        # Fit image to canvas
        self.root.update_idletasks()
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)

        img_copy = img.copy()
        img_copy.thumbnail((cw, ch))

        self.current_image = img_copy
        self.tk_image = ImageTk.PhotoImage(img_copy)

        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.tk_image, anchor="center")

    def _on_resize(self, event):
        # Re-render image on resize (avoid doing it constantly during startup)
        if self.current_image_path and event.widget == self.root:
            self._show_image(self.current_image_path)

    # ---------------- Button callbacks ---------------- #

    def load_imagery(self):
        types = [
            ("Image files", "*.png *.jpg *.jpeg *.tif *.tiff"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(title="Select imagery file", filetypes=types)
        if not path:
            return

        self.current_image_path = path
        self.lbl_imagery.config(text=os.path.basename(path), foreground="black")
        self._set_status(f"Loaded imagery: {os.path.basename(path)}")
        self._show_image(path)

    def load_geodata(self):
        path = filedialog.askopenfilename(title="Select geological/survey data file")
        if not path:
            return

        self.lbl_geodata.config(text=os.path.basename(path), foreground="black")
        self._set_status(f"Loaded geological data: {os.path.basename(path)}")

    def run_analysis(self):
        if not self.current_image_path:
            messagebox.showwarning("No imagery", "Please load an imagery file first.")
            return

        if self._analysis_running:
            return  # avoid double run

        self._analysis_running = True
        self.progress["value"] = 0
        self._set_status("Running analysis...")

        # Run fake analysis in a worker thread, but UI updates must happen on main thread
        t = threading.Thread(target=self._fake_analysis_worker, daemon=True)
        t.start()

    def _fake_analysis_worker(self):
        start = time.time()
        steps = 20

        for i in range(1, steps + 1):
            time.sleep(0.15)
            progress_value = i / steps * 100
            self.root.after(0, self._set_progress_safe, progress_value)

        elapsed = time.time() - start

        # Fake results (same as your original)
        tiles = 1000
        targets = 57

        def finish():
            self.tiles_var.set(str(tiles))
            self.targets_var.set(str(targets))
            self.time_var.set(f"{elapsed:.1f}")

            self._set_status("Analysis complete.")
            self._log(
                f"Conf≥{self.conf_var.get():.2f}, Tile={self.tile_size.get()}, "
                f"Tiles={tiles}, Targets={targets}"
            )
            self._analysis_running = False

        self.root.after(0, finish)

    def _set_progress_safe(self, value: float):
        self.progress["value"] = value

    def export_results(self):
        if self.tiles_var.get() == "-":
            messagebox.showinfo("No results", "Run an analysis before exporting.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            with open(path, "w") as f:
                f.write("AI Geological Target Recognition - Run Summary\n")
                f.write("------------------------------------------------\n")
                f.write(f"Imagery file: {self.current_image_path}\n")
                f.write(f"Imagery type: {self.imagery_type.get()}\n")
                f.write("Mineral selection: Removed\n")
                f.write(f"Confidence threshold: {self.conf_var.get():.2f}\n")
                f.write(f"Tile size: {self.tile_size.get()}\n\n")
                f.write(f"Tiles processed: {self.tiles_var.get()}\n")
                f.write(f"Targets detected: {self.targets_var.get()}\n")
                f.write(f"Processing time (s): {self.time_var.get()}\n")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export results:\n{e}")
            self._log(f"Error exporting results: {e}")
        else:
            self._set_status(f"Results exported to {path}")
            messagebox.showinfo("Export complete", "Results exported successfully.")


if __name__ == "__main__":
    print("Starting GUI...")
    root = tk.Tk()
    root.title("DEBUG: Window should appear")
    root.geometry("600x400")

    app = GeoTargetApp(root)  # or whatever your class name is

    # Force window to front
    root.lift()
    root.attributes("-topmost", True)
    root.after(200, lambda: root.attributes("-topmost", False))

    print("Entering mainloop...")
    root.mainloop()
    print("Exited mainloop.")