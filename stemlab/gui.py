import sys
import os
import threading
import numpy as np
import soundfile as sf
import sounddevice as sd

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
    QTextEdit, QFileDialog, QMessageBox, QTabWidget, QLineEdit,
    QInputDialog, QTableWidget, QTableWidgetItem, QHeaderView
)
from PyQt5.QtCore import pyqtSignal, QObject

from .config import (
    ensure_dirs, INSTRUMENT_LABELS, CLIP_DURATION,
    CONFIDENCE_THRESHOLD, SAMPLE_RATE
)
from .audio_io import list_input_devices, record_sample
from .train import train_classifier
from .predict import recognize_live, predict_from_audio
from .separate import separate_file, separate_live, LiveGroupSeparator


class Worker(QObject):
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
            self.finished.emit(str(result) if result is not None else "Done")
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}")


class StemLabGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        ensure_dirs()
        self.setWindowTitle("StemLab — Offline Instrument Recognition & Separation")
        self.setGeometry(100, 100, 1000, 720)

        tabs = QTabWidget()
        tabs.addTab(self._build_record_tab(), "Record")
        tabs.addTab(self._build_train_tab(), "Train")
        tabs.addTab(self._build_predict_tab(), "Predict")
        tabs.addTab(self._build_separate_tab(), "Separate")
        self.setCentralWidget(tabs)

        self._devices = list_input_devices()
        self._populate_devices()
        self._playing = False
        self._live_sep = None

    # ---------- shared helpers ----------
    def _populate_devices(self):
        for combo in [self.rec_device, self.pred_device, self.sep_device]:
            combo.clear()
            combo.addItem("default", None)
            for idx, name, ch, sr in self._devices:
                combo.addItem(f"[{idx}] {name}", idx)

    def _make_log(self):
        te = QTextEdit()
        te.setReadOnly(True)
        return te

    def _append(self, te, msg):
        te.append(msg)

    def _run_in_thread(self, fn, log_widget, *args, **kwargs):
        worker = Worker(fn, *args, **kwargs)
        worker.finished.connect(lambda m: self._append(log_widget, f"[DONE] {m}"))
        worker.error.connect(lambda e: self._append(log_widget, f"[ERROR] {e}"))
        t = threading.Thread(target=worker.run, daemon=True)
        t.start()
        return t

    # ---------- Record tab ----------
    def _build_record_tab(self):
        w = QWidget()
        layout = QVBoxLayout()

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Label:"))
        self.rec_label = QComboBox()
        self.rec_label.addItems(INSTRUMENT_LABELS)
        row1.addWidget(self.rec_label)

        row1.addWidget(QLabel("Device:"))
        self.rec_device = QComboBox()
        row1.addWidget(self.rec_device)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Duration (s):"))
        self.rec_duration = QDoubleSpinBox()
        self.rec_duration.setValue(CLIP_DURATION)
        self.rec_duration.setRange(0.5, 60.0)
        row2.addWidget(self.rec_duration)

        row2.addWidget(QLabel("Count:"))
        self.rec_count = QSpinBox()
        self.rec_count.setValue(1)
        self.rec_count.setRange(1, 100)
        row2.addWidget(self.rec_count)

        self.rec_btn = QPushButton("Start Recording")
        self.rec_btn.clicked.connect(self.on_record)
        row2.addWidget(self.rec_btn)
        layout.addLayout(row2)

        self.rec_log = self._make_log()
        layout.addWidget(self.rec_log)
        w.setLayout(layout)
        return w

    def on_record(self):
        label = self.rec_label.currentText()
        duration = self.rec_duration.value()
        count = self.rec_count.value()
        device = self.rec_device.currentData()

        def do():
            for i in range(count):
                self._append(self.rec_log, f"--- Clip {i+1}/{count} ---")
                record_sample(label, duration, device=device)

        self._run_in_thread(do, self.rec_log)

    # ---------- Train tab ----------
    def _build_train_tab(self):
        w = QWidget()
        layout = QVBoxLayout()
        self.train_btn = QPushButton("Train Classifier")
        self.train_btn.clicked.connect(self.on_train)
        layout.addWidget(self.train_btn)
        self.train_log = self._make_log()
        layout.addWidget(self.train_log)
        w.setLayout(layout)
        return w

    def on_train(self):
        self._run_in_thread(train_classifier, self.train_log)

    # ---------- Predict tab ----------
    def _build_predict_tab(self):
        w = QWidget()
        layout = QVBoxLayout()

        row = QHBoxLayout()
        row.addWidget(QLabel("Device:"))
        self.pred_device = QComboBox()
        row.addWidget(self.pred_device)

        row.addWidget(QLabel("Duration (s):"))
        self.pred_duration = QDoubleSpinBox()
        self.pred_duration.setValue(CLIP_DURATION)
        self.pred_duration.setRange(0.5, 60.0)
        row.addWidget(self.pred_duration)

        self.pred_btn = QPushButton("Listen & Predict")
        self.pred_btn.clicked.connect(self.on_predict)
        row.addWidget(self.pred_btn)
        layout.addLayout(row)

        self.pred_log = self._make_log()
        layout.addWidget(self.pred_log)
        w.setLayout(layout)
        return w

    def on_predict(self):
        duration = self.pred_duration.value()
        device = self.pred_device.currentData()

        def do():
            label, conf, probs = recognize_live(duration, device=device)
            if conf >= CONFIDENCE_THRESHOLD:
                self._append(self.pred_log,
                             f"Prediction: {label} (confidence: {conf:.2%})")
            else:
                top = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
                text = f"Low confidence: {conf:.2%} for '{label}'\nTop candidates:\n"
                for i, (lbl, p) in enumerate(top):
                    text += f"  {i+1}. {lbl}: {p:.2%}\n"
                self._append(self.pred_log, text)
                self._ask_confirmation(top)

        self._run_in_thread(do, self.pred_log)

    def _ask_confirmation(self, top):
        items = [f"{lbl} ({p:.2%})" for lbl, p in top] + ["Skip"]
        choice, ok = QInputDialog.getItem(
            self, "Confirm instrument",
            "The model is uncertain. Pick the correct instrument:",
            items, 0, False
        )
        if ok:
            self._append(self.pred_log, f"User confirmed: {choice}")

    # ---------- Separate tab ----------
    def _build_separate_tab(self):
        w = QWidget()
        layout = QVBoxLayout()

        # Live mix controls
        live_row = QHBoxLayout()
        live_row.addWidget(QLabel("Live device:"))
        self.sep_device = QComboBox()
        live_row.addWidget(self.sep_device)

        live_row.addWidget(QLabel("Capture (s):"))
        self.sep_capture_dur = QDoubleSpinBox()
        self.sep_capture_dur.setValue(15.0)
        self.sep_capture_dur.setRange(2.0, 120.0)
        live_row.addWidget(self.sep_capture_dur)

        self.sep_live_btn = QPushButton("Capture Live Mix & Separate")
        self.sep_live_btn.clicked.connect(self.on_separate_live)
        live_row.addWidget(self.sep_live_btn)

        self.sep_live_loop_btn = QPushButton("Start Live Group Loop")
        self.sep_live_loop_btn.clicked.connect(self.on_start_live_loop)
        live_row.addWidget(self.sep_live_loop_btn)

        self.sep_live_stop_btn = QPushButton("Stop")
        self.sep_live_stop_btn.clicked.connect(self.on_stop_live_loop)
        self.sep_live_stop_btn.setEnabled(False)
        live_row.addWidget(self.sep_live_stop_btn)
        layout.addLayout(live_row)

        # File input controls
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Input file:"))
        self.sep_input = QLineEdit()
        row1.addWidget(self.sep_input)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self.on_browse_input)
        row1.addWidget(browse)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Output dir:"))
        self.sep_output = QLineEdit("stems")
        row2.addWidget(self.sep_output)
        layout.addLayout(row2)

        self.sep_btn = QPushButton("Separate File")
        self.sep_btn.clicked.connect(self.on_separate)
        layout.addWidget(self.sep_btn)

        # Stems / groups table
        self.stem_table = QTableWidget(0, 5)
        self.stem_table.setHorizontalHeaderLabels(
            ["Group", "Path", "Size", "Play", "Recognized"]
        )
        self.stem_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.stem_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.stem_table.setVisible(False)
        layout.addWidget(self.stem_table)

        self.sep_log = self._make_log()
        layout.addWidget(self.sep_log)
        w.setLayout(layout)
        return w

    def on_browse_input(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select audio file", "",
            "Audio files (*.wav *.flac *.ogg *.mp3);;All files (*)"
        )
        if path:
            self.sep_input.setText(path)

    def on_separate(self):
        inp = self.sep_input.text().strip()
        out = self.sep_output.text().strip() or "stems"
        if not inp or not os.path.exists(inp):
            QMessageBox.warning(self, "Missing input", "Please choose an existing audio file.")
            return

        result_holder = {}

        def do_and_store():
            written = separate_file(inp, out)
            result_holder["written"] = written
            return written

        worker = Worker(do_and_store)
        worker.finished.connect(lambda _m: self._on_separation_done(result_holder.get("written", [])))
        worker.error.connect(lambda e: self._append(self.sep_log, f"[ERROR] {e}"))
        threading.Thread(target=worker.run, daemon=True).start()

    def on_separate_live(self):
        device = self.sep_device.currentData()
        duration = self.sep_capture_dur.value()
        out = self.sep_output.text().strip() or "stems"
        result_holder = {}

        def do_and_store():
            written = separate_live(duration, out, capture_device=device, model_device="cpu")
            result_holder["written"] = written
            return written

        worker = Worker(do_and_store)
        worker.finished.connect(lambda _m: self._on_separation_done(result_holder.get("written", [])))
        worker.error.connect(lambda e: self._append(self.sep_log, f"[ERROR] {e}"))
        threading.Thread(target=worker.run, daemon=True).start()

    def on_start_live_loop(self):
        device = self.sep_device.currentData()
        duration = self.sep_capture_dur.value()
        out = self.sep_output.text().strip() or "stems_live"

        self._live_sep = LiveGroupSeparator(
            capture_device=device,
            capture_seconds=duration,
            output_dir=out,
            model_device="cpu"
        )
        self.sep_live_loop_btn.setEnabled(False)
        self.sep_live_stop_btn.setEnabled(True)
        self._append(self.sep_log,
                     f"Live group loop started (capture {duration}s per cycle). "
                     "Updates are per cycle, not real-time.")

        def on_cycle(stems):
            self._on_live_cycle(stems)

        def on_error(msg):
            self._append(self.sep_log, f"[LIVE ERROR] {msg}")

        self._live_sep.start(on_cycle=on_cycle, on_error=on_error)

    def on_stop_live_loop(self):
        if self._live_sep:
            self._live_sep.stop()
            self._live_sep = None
        self.sep_live_loop_btn.setEnabled(True)
        self.sep_live_stop_btn.setEnabled(False)
        self._append(self.sep_log, "Live group loop stopped.")

    def _on_live_cycle(self, stems):
        self._on_separation_done(list(stems.values()))
        self._append(self.sep_log, "Cycle done: " + ", ".join(stems.keys()))

    # ---------- Stems table ----------
    def _on_separation_done(self, written):
        if not written:
            return
        self.stem_table.setRowCount(0)
        self.stem_table.setVisible(True)

        for path in written:
            row = self.stem_table.rowCount()
            self.stem_table.insertRow(row)

            name = os.path.splitext(os.path.basename(path))[0]
            try:
                size_kb = os.path.getsize(path) / 1024.0
                size_txt = f"{size_kb:.1f} KB"
            except OSError:
                size_txt = "?"

            self.stem_table.setItem(row, 0, QTableWidgetItem(name))
            self.stem_table.setItem(row, 1, QTableWidgetItem(path))
            self.stem_table.setItem(row, 2, QTableWidgetItem(size_txt))

            play_btn = QPushButton("▶ Play")
            play_btn.clicked.connect(lambda _checked=False, p=path: self._play_file(p))
            self.stem_table.setCellWidget(row, 3, play_btn)

            self.stem_table.setItem(row, 4, QTableWidgetItem("—"))

        threading.Thread(target=self._recognize_stems, args=(written,), daemon=True).start()

    # ---------- Playback ----------
    def _play_file(self, path):
        try:
            sd.stop()
            audio, sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            sd.play(audio, sr)
            self._playing = True
            self._append(self.sep_log, f"Playing: {os.path.basename(path)}")
        except Exception as e:
            self._append(self.sep_log, f"[PLAY ERROR] {e}")

    # ---------- Per-stem recognition ----------
    def _recognize_stems(self, written):
        for path in written:
            name = os.path.splitext(os.path.basename(path))[0]
            result = self._recognize_one_stem(path)
            self._set_stem_recognition(name, result)

    def _recognize_one_stem(self, path):
        try:
            import librosa
            audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            if len(audio) == 0:
                return "—"

            window_len = int(CLIP_DURATION * SAMPLE_RATE)
            if len(audio) <= window_len:
                windows = [audio]
            else:
                n = min(5, max(1, len(audio) // window_len))
                step = max(1, (len(audio) - window_len) // max(1, n - 1)) if n > 1 else 0
                windows = [audio[i * step:i * step + window_len] for i in range(n)]

            all_probs = {}
            n_windows = 0
            for w in windows:
                peak = np.max(np.abs(w))
                if peak > 0:
                    w = w / peak * 0.95
                try:
                    label, conf, probs = predict_from_audio(w)
                except Exception:
                    continue
                for k, v in probs.items():
                    all_probs[k] = all_probs.get(k, 0.0) + v
                n_windows += 1

            if n_windows == 0:
                return "—"
            for k in all_probs:
                all_probs[k] /= n_windows
            best = max(all_probs.items(), key=lambda x: x[1])
            return f"{best[0]} ({best[1]:.0%})"
        except Exception as e:
            return f"err: {type(e).__name__}"

    def _set_stem_recognition(self, stem_name, text):
        for row in range(self.stem_table.rowCount()):
            item = self.stem_table.item(row, 0)
            if item and item.text() == stem_name:
                self.stem_table.setItem(row, 4, QTableWidgetItem(text))
                break


def main():
    app = QApplication(sys.argv)
    win = StemLabGUI()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()