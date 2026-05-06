import os
import shutil
import tempfile
import traceback
import uuid
from dataclasses import dataclass
from typing import Callable

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import fftconvolve

try:
    import librosa
except Exception as exc:
    librosa = None
    _LIBROSA_IMPORT_ERROR = exc


from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtCore import QUrl


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        QMessageBox.critical(
            None,
            "FFmpeg Not Found",
            "ffmpeg was not found on PATH. Install ffmpeg or add it to PATH, then try again.",
        )
        raise SystemExit(1)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 0:
        return audio
    return (audio / peak * 0.95).astype(np.float32)


def note_name_to_semitones(note: str) -> float:
    note_map = {
        "C": 0,
        "C#": 1,
        "Db": 1,
        "D": 2,
        "D#": 3,
        "Eb": 3,
        "E": 4,
        "F": 5,
        "F#": 6,
        "Gb": 6,
        "G": 7,
        "G#": 8,
        "Ab": 8,
        "A": 9,
        "A#": 10,
        "Bb": 10,
        "B": 11,
    }
    return float(note_map.get(note, 0))


def build_reverb_ir(sample_rate: int, decay_seconds: float, brightness: float) -> np.ndarray:
    duration = max(0.2, float(decay_seconds))
    length = int(sample_rate * duration)
    t = np.linspace(0.0, duration, length, endpoint=False)
    decay = np.exp(-(2.2 + 5.0 * (1.0 - brightness)) * t)
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(length).astype(np.float32)
    impulse = noise * decay
    impulse[0] += 1.0
    return impulse.astype(np.float32)


def apply_reverb(
    audio: np.ndarray,
    sample_rate: int,
    mix: float,
    decay_seconds: float,
    brightness: float,
    predelay_ms: float,
    diffusion: float,
) -> np.ndarray:
    ir = build_reverb_ir(sample_rate, decay_seconds, brightness)
    predelay_samples = int(sample_rate * max(0.0, predelay_ms) / 1000.0)
    if predelay_samples > 0:
        ir = np.pad(ir, (predelay_samples, 0))
    if diffusion > 0:
        kernel = np.array([1.0 - diffusion, diffusion], dtype=np.float32)
        ir = np.convolve(ir, kernel, mode="full").astype(np.float32)
    wet = fftconvolve(audio, ir, mode="full")[: audio.shape[-1]]
    mix = float(np.clip(mix, 0.0, 1.0))
    mixed = (1.0 - mix) * audio + mix * wet
    return mixed.astype(np.float32)


def slow_and_reverb(
    input_path: str,
    output_path: str,
    target_rate: float = 0.88,
    reverb_mix: float = 0.28,
    reverb_decay: float = 1.8,
    reverb_brightness: float = 0.6,
    reverb_predelay_ms: float = 20.0,
    reverb_diffusion: float = 0.4,
    progress_callback=None,
    start_ms: float = 0,
    duration_ms: float = -1,
) -> None:
    if librosa is None:
        raise RuntimeError(f"librosa is required but could not be imported: {_LIBROSA_IMPORT_ERROR}")

    if progress_callback is not None:
        progress_callback(10, "Loading audio")

    offset = start_ms / 1000.0
    duration = duration_ms / 1000.0 if duration_ms > 0 else None
    audio, sr = librosa.load(input_path, sr=None, mono=False, offset=offset, duration=duration)
    if audio.ndim == 1:
        audio = audio[np.newaxis, :]

    if progress_callback is not None:
        progress_callback(20, "Preparing channels")

    processed = []
    total_channels = audio.shape[0]
    for index, channel in enumerate(audio):
        if progress_callback is not None:
            progress_callback(25 + int((index / max(total_channels, 1)) * 45), f"Processing channel {index + 1} of {total_channels}")
        slowed = librosa.effects.time_stretch(channel.astype(np.float32), rate=target_rate)
        reverbed = apply_reverb(
            slowed,
            sr,
            reverb_mix,
            reverb_decay,
            reverb_brightness,
            reverb_predelay_ms,
            reverb_diffusion,
        )
        processed.append(reverbed)

    if progress_callback is not None:
        progress_callback(80, "Mixing output")

    max_len = max(channel.shape[-1] for channel in processed)
    output = np.zeros((len(processed), max_len), dtype=np.float32)
    for idx, channel in enumerate(processed):
        output[idx, : channel.shape[-1]] = channel[:max_len]

    if output.shape[0] == 1:
        final_audio = normalize_audio(output[0])
    else:
        final_audio = normalize_audio(output.T)

    if progress_callback is not None:
        progress_callback(90, "Writing file")

    sf.write(output_path, final_audio, sr)

    if progress_callback is not None:
        progress_callback(100, "Done")


class ProcessingWorker(QObject):
    progress = Signal(int, str)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        input_path: str,
        temp_output_path: str,
        target_rate: float,
        reverb_mix: float,
        reverb_decay: float,
        reverb_brightness: float,
        reverb_predelay_ms: float,
        reverb_diffusion: float,
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.temp_output_path = temp_output_path
        self.target_rate = target_rate
        self.reverb_mix = reverb_mix
        self.reverb_decay = reverb_decay
        self.reverb_brightness = reverb_brightness
        self.reverb_predelay_ms = reverb_predelay_ms
        self.reverb_diffusion = reverb_diffusion
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    def _check_cancelled(self) -> None:
        if self._is_cancelled:
            raise RuntimeError("Processing cancelled.")

    def run(self) -> None:
        try:
            slow_and_reverb(
                self.input_path,
                self.temp_output_path,
                target_rate=self.target_rate,
                reverb_mix=self.reverb_mix,
                reverb_decay=self.reverb_decay,
                reverb_brightness=self.reverb_brightness,
                reverb_predelay_ms=self.reverb_predelay_ms,
                reverb_diffusion=self.reverb_diffusion,
                progress_callback=self._emit_progress,
            )
            self._check_cancelled()
            self.progress.emit(100, "Rendering complete")
            self.finished.emit(self.temp_output_path)
        except Exception:
            self.failed.emit(traceback.format_exc())

    def _emit_progress(self, value: int, stage: str) -> None:
        self._check_cancelled()
        self.progress.emit(value, stage)


class PreviewRenderWorker(QObject):
    progress = Signal(int, str)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, input_path: str, preview_path: str, settings: "Selection", start_ms: float = 0, duration_ms: float = -1):
        super().__init__()
        self.input_path = input_path
        self.preview_path = preview_path
        self.settings = settings
        self.start_ms = start_ms
        self.duration_ms = duration_ms

    def run(self) -> None:
        try:
            slow_and_reverb(
                self.input_path,
                self.preview_path,
                target_rate=self.settings.target_rate,
                reverb_mix=self.settings.reverb_mix,
                reverb_decay=self.settings.reverb_decay,
                reverb_brightness=self.settings.reverb_brightness,
                reverb_predelay_ms=self.settings.reverb_predelay_ms,
                reverb_diffusion=self.settings.reverb_diffusion,
                progress_callback=self.progress.emit,
                start_ms=self.start_ms,
                duration_ms=self.duration_ms,
            )
            self.finished.emit(self.preview_path)
        except Exception:
            self.failed.emit(traceback.format_exc())


@dataclass
class Selection:
    input_path: str
    temp_output_path: str
    target_rate: float = 0.88
    reverb_mix: float = 0.28
    reverb_decay: float = 1.8
    reverb_brightness: float = 0.6
    reverb_predelay_ms: float = 20.0
    reverb_diffusion: float = 0.4
    pitch_semitones: float = 0.0
    cents: int = 0
    slow_confirmed: bool = False
    reverb_confirmed: bool = False


class SlowDownDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, initial_rate: float = 0.88):
        super().__init__(parent)
        self.setWindowTitle("Slowed Down Control")
        self.setWindowModality(Qt.ApplicationModal)
        self.setFixedSize(520, 200)
        self._base_rate = initial_rate
        self._selected_note = "C"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(5)

        def framed_group(label_text: str) -> tuple[QFrame, QVBoxLayout]:
            frame = QFrame()
            frame.setFrameShape(QFrame.StyledPanel)
            frame.setFrameShadow(QFrame.Sunken)
            group_layout = QVBoxLayout(frame)
            group_layout.setContentsMargins(6, 4, 6, 4)
            group_layout.setSpacing(3)
            tiny = QLabel(label_text)
            tiny_font = QFont()
            tiny_font.setPointSize(8)
            tiny_font.setBold(True)
            tiny.setFont(tiny_font)
            group_layout.addWidget(tiny)
            return frame, group_layout

        pitch_frame, pitch_layout = framed_group("Pitch / Cent")
        pitch_row = QHBoxLayout()
        pitch_row.setSpacing(4)
        self.pitch_value = QSpinBox()
        self.pitch_value.setRange(-12, 12)
        self.pitch_value.setValue(0)
        self.pitch_value.setSuffix(" st")
        self.pitch_value.setFixedWidth(80)

        self.cents_value = QSpinBox()
        self.cents_value.setRange(-100, 100)
        self.cents_value.setValue(0)
        self.cents_value.setSuffix(" ct")
        self.cents_value.setFixedWidth(80)

        pitch_row.addWidget(self.pitch_value)
        pitch_row.addWidget(self.cents_value)
        pitch_row.addStretch(1)
        pitch_layout.addLayout(pitch_row)

        note_frame, note_layout = framed_group("Target Note (Relative to C)")
        self.note_slider = QSlider(Qt.Horizontal)
        self.note_slider.setRange(0, 11)
        self.note_slider.setTickPosition(QSlider.TicksBelow)
        self.note_slider.setTickInterval(1)
        self.note_slider.setValue(0)
        self.note_label = QLabel("Note: C (0.00 st)")
        self.note_label.setAlignment(Qt.AlignCenter)
        note_layout.addWidget(self.note_slider)
        note_layout.addWidget(self.note_label)

        rate_frame, rate_layout = framed_group("Final Rate")
        self.rate_value = QLabel(f"{initial_rate:.2f}x")
        self.rate_value.setAlignment(Qt.AlignCenter)
        rate_font = QFont()
        rate_font.setPointSize(12)
        rate_font.setBold(True)
        self.rate_value.setFont(rate_font)
        rate_layout.addWidget(self.rate_value)

        layout.addWidget(pitch_frame)
        layout.addWidget(note_frame)
        layout.addWidget(rate_frame)

        buttons = QHBoxLayout()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton("Apply")
        ok_btn.clicked.connect(self.accept)
        ok_btn.setDefault(True)
        buttons.addStretch(1)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)

        self.pitch_value.valueChanged.connect(self._update_rate)
        self.cents_value.valueChanged.connect(self._update_rate)
        self.note_slider.valueChanged.connect(self._update_note)

    def _update_note(self) -> None:
        notes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        idx = self.note_slider.value()
        self._selected_note = notes[idx]
        st = note_name_to_semitones(self._selected_note)
        self.note_label.setText(f"Note: {self._selected_note} ({st:.2f} st)")
        self._update_rate()

    def _update_rate(self) -> None:
        st = self.pitch_value.value()
        ct = self.cents_value.value()
        note_st = note_name_to_semitones(self._selected_note)
        total_st = st + (ct / 100.0) + note_st
        rate = 2 ** (total_st / 12.0)
        if total_st > 0:
            rate = 1.0 / rate
        else:
            rate = 2 ** (abs(total_st) / 12.0)
            rate = 1.0 / rate

        self._base_rate = float(np.clip(0.88 * rate, 0.5, 1.5))
        self.rate_value.setText(f"{self._base_rate:.2f}x")

    def rate(self) -> float:
        return self._base_rate

    def pitch_semitones(self) -> float:
        return float(self.pitch_value.value())

    def cents(self) -> int:
        return self.cents_value.value()


class ReverbDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, initial_mix: float = 0.28):
        super().__init__(parent)
        self.setWindowTitle("Reverb Control")
        self.setWindowModality(Qt.ApplicationModal)
        self.setFixedSize(420, 360)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        def create_slider_group(label_text: str, min_val: int, max_val: int, initial_val: int, suffix: str = ""):
            group = QVBoxLayout()
            header = QHBoxLayout()
            label = QLabel(label_text)
            val_label = QLabel(f"{initial_val}{suffix}")
            header.addWidget(label)
            header.addStretch(1)
            header.addWidget(val_label)

            slider = QSlider(Qt.Horizontal)
            slider.setRange(min_val, max_val)
            slider.setValue(initial_val)

            def update_label(v):
                val_label.setText(f"{v}{suffix}")

            slider.valueChanged.connect(update_label)
            group.addLayout(header)
            group.addWidget(slider)
            return group, slider

        mix_group, self.mix_slider = create_slider_group("Mix", 0, 100, int(initial_mix * 100), "%")
        decay_group, self.decay_slider = create_slider_group("Decay", 1, 100, 18, "s")
        predelay_group, self.predelay_slider = create_slider_group("Pre-delay", 0, 200, 20, "ms")
        bright_group, self.bright_slider = create_slider_group("Brightness", 0, 100, 60, "%")
        diff_group, self.diff_slider = create_slider_group("Diffusion", 0, 100, 40, "%")

        layout.addLayout(mix_group)
        layout.addLayout(decay_group)
        layout.addLayout(predelay_group)
        layout.addLayout(bright_group)
        layout.addLayout(diff_group)

        buttons = QHBoxLayout()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton("Apply")
        ok_btn.clicked.connect(self.accept)
        ok_btn.setDefault(True)
        buttons.addStretch(1)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)

    def mix(self) -> float:
        return self.mix_slider.value() / 100.0

    def decay(self) -> float:
        return self.decay_slider.value() / 10.0

    def predelay(self) -> float:
        return float(self.predelay_slider.value())

    def brightness(self) -> float:
        return self.bright_slider.value() / 100.0

    def diffusion(self) -> float:
        return self.diff_slider.value() / 100.0


class WaveformWidget(QWidget):
    rangeChanged = Signal(float, float)
    cursorChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.samples = np.zeros(0, dtype=np.float32)
        self.duration_ms = 0
        self.cursor = 0.0
        self.selection_start = 0.0
        self.selection_end = 1.0
        self.setMinimumHeight(120)
        self._dragging = None

    def set_audio(self, samples: np.ndarray) -> None:
        self.samples = samples
        self.update()

    def set_duration(self, duration_ms: int) -> None:
        self.duration_ms = duration_ms
        self.update()

    def set_cursor(self, ratio: float) -> None:
        self.cursor = float(np.clip(ratio, 0.0, 1.0))
        self.update()

    def set_range(self, start: float, end: float) -> None:
        self.selection_start = float(np.clip(start, 0.0, 1.0))
        self.selection_end = float(np.clip(end, self.selection_start, 1.0))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        ratio = x / max(1, self.width())
        dist_start = abs(ratio - self.selection_start)
        dist_end = abs(ratio - self.selection_end)
        dist_cursor = abs(ratio - self.cursor)

        threshold = 0.05
        if dist_start < threshold and dist_start <= dist_end and dist_start <= dist_cursor:
            self._dragging = "start"
        elif dist_end < threshold and dist_end <= dist_cursor:
            self._dragging = "end"
        else:
            self._dragging = "cursor"
            self.cursor = ratio
            self.cursorChanged.emit(self.cursor)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging is None:
            return
        x = event.position().x()
        ratio = float(np.clip(x / max(1, self.width()), 0.0, 1.0))
        if self._dragging == "start":
            self.selection_start = min(ratio, self.selection_end - 0.01)
            self.rangeChanged.emit(self.selection_start, self.selection_end)
        elif self._dragging == "end":
            self.selection_end = max(ratio, self.selection_start + 0.01)
            self.rangeChanged.emit(self.selection_start, self.selection_end)
        elif self._dragging == "cursor":
            self.cursor = ratio
            self.cursorChanged.emit(self.cursor)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = None

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width = self.width()
        height = self.height()

        painter.fillRect(0, 0, width, height, QColor(30, 30, 30))

        if self.samples.size == 0:
            return

        painter.setPen(QPen(QColor(60, 60, 60), 1))
        painter.drawLine(0, height // 2, width, height // 2)

        start_x = int(width * self.selection_start)
        end_x = int(width * self.selection_end)
        painter.fillRect(start_x, 0, end_x - start_x, height, QColor(255, 255, 255, 25))

        painter.setPen(QPen(QColor(100, 150, 255), 1))
        step = max(1, len(self.samples) // width)
        points = []
        for i in range(0, width):
            chunk = self.samples[i * step : (i + 1) * step]
            if chunk.size == 0:
                continue
            v = np.max(np.abs(chunk))
            py = int(v * (height // 2) * 0.8)
            painter.drawLine(i, height // 2 - py, i, height // 2 + py)

        def draw_full_arrow(x: int):
            painter.setBrush(QColor(255, 70, 70))
            painter.setPen(Qt.NoPen)
            poly = [
                (x - 6, 0),
                (x + 6, 0),
                (x, 10),
            ]
            from PySide6.QtGui import QPolygon, QPoint

            painter.drawPolygon(QPolygon([QPoint(p[0], p[1]) for p in poly]))

        def draw_half_arrow(x: int, left: bool):
            painter.setBrush(QColor(100, 150, 255))
            painter.setPen(Qt.NoPen)
            if left:
                poly = [(x, 0), (x + 8, 0), (x, 12)]
            else:
                poly = [(x, 0), (x - 8, 0), (x, 12)]
            from PySide6.QtGui import QPolygon, QPoint

            painter.drawPolygon(QPolygon([QPoint(p[0], p[1]) for p in poly]))

        waveform_bottom = height
        painter.setPen(QPen(QColor(100, 150, 255), 2))
        painter.drawLine(start_x, 0, start_x, waveform_bottom)
        painter.drawLine(end_x, 0, end_x, waveform_bottom)

        cursor_x = int((width - 1) * self.cursor)
        painter.setPen(QPen(QColor(255, 70, 70), 2))
        painter.drawLine(cursor_x, 0, cursor_x, waveform_bottom)
        draw_half_arrow(start_x, left=True)
        draw_half_arrow(end_x, left=False)
        draw_full_arrow(cursor_x)


class PreviewDialog(QDialog):
    renderRequested = Signal(float, float)

    def __init__(self, parent: QWidget | None, audio_path: str, show_render: bool = True) -> None:
        super().__init__(parent)
        self.setWindowTitle("Preview" if show_render else "Rendered Preview")
        self.setFixedSize(760, 340)
        self.audio_path = audio_path
        self.show_render = show_render
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.playbackStateChanged.connect(self._sync_play_button)
        self.player.positionChanged.connect(self._sync_cursor)
        self.player.durationChanged.connect(self._sync_duration)
        self.duration_ms = 0
        self.preview_start_ms = 0
        self.preview_length_ms = 5000
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self.player.stop)

        self._load_audio()
        self._build_ui()

    def _load_audio(self) -> None:
        samples = None
        sr = 44100
        try:
            if librosa is not None:
                samples, sr = librosa.load(self.audio_path, sr=12000, mono=True)
        except Exception:
            samples = None

        if samples is None:
            try:
                samples, sr = sf.read(self.audio_path, always_2d=False)
            except Exception:
                samples = None

        if samples is None:
            self.audio_samples = np.zeros(1, dtype=np.float32)
            self.sample_rate = 44100
            self.duration_ms = 0
            return

        samples_array = np.asarray(samples)
        self.audio_samples = samples_array
        self.sample_rate = sr
        sample_count = len(samples_array) if samples_array.ndim == 1 else samples_array.shape[0]
        self.duration_ms = int(sample_count / max(1, sr) * 1000)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.waveform = WaveformWidget(self)
        self.waveform.set_audio(self.audio_samples)
        self.waveform.set_duration(self.duration_ms)
        self.waveform.setMouseTracking(True)

        self.play_button = QPushButton("Play" if not self.show_render else "Preview 5s")
        self.play_button.setFixedSize(100, 26)
        self.play_button.clicked.connect(self.play_preview)

        self.render_button = QPushButton("Render Preview")
        self.render_button.setFixedSize(120, 26)
        self.render_button.clicked.connect(self._request_render)
        self.render_button.setStyleSheet("background-color: #2c3e50; color: white; font-weight: bold;")
        if not self.show_render:
            self.render_button.hide()

        self.start_box = QSpinBox()
        self.start_box.setRange(0, 999999)
        self.start_box.setSuffix(" ms")
        self.start_box.setValue(0)
        self.start_box.valueChanged.connect(self._sync_preview_state)
        self.start_box.valueChanged.connect(self._sync_waveform_range)

        self.length_box = QSpinBox()
        self.length_box.setRange(1000, 30000)
        self.length_box.setSuffix(" ms")
        self.length_box.setValue(min(5000, self.duration_ms) if self.duration_ms > 0 else 5000)
        self.length_box.valueChanged.connect(self._sync_preview_state)
        self.length_box.valueChanged.connect(self._sync_waveform_range)
        self.waveform.rangeChanged.connect(self._waveform_range_changed)
        self.waveform.cursorChanged.connect(self._waveform_cursor_changed)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        controls.addWidget(self.start_box)
        controls.addWidget(self.length_box)
        controls.addStretch(1)
        controls.addWidget(self.render_button)
        controls.addWidget(self.play_button)

        layout.addWidget(self.waveform)
        layout.addLayout(controls)
        self._sync_duration(self.duration_ms)
        self._sync_waveform_range()
        self._sync_preview_state()

    def _request_render(self) -> None:
        self.renderRequested.emit(float(self.preview_start_ms), float(self.preview_length_ms))

    def _sync_preview_state(self) -> None:
        self.preview_start_ms = self.start_box.value()
        self.preview_length_ms = self.length_box.value()
        self.waveform.set_cursor(self.preview_start_ms / max(1, self.duration_ms))

    def _sync_waveform_range(self) -> None:
        if self.duration_ms > 0:
            start_ratio = self.start_box.value() / self.duration_ms
            end_ratio = min(1.0, (self.start_box.value() + self.length_box.value()) / self.duration_ms)
            self.waveform.set_range(start_ratio, end_ratio)

    def _sync_duration(self, duration: int) -> None:
        if duration <= 0 and self.duration_ms > 0:
            duration = self.duration_ms
        self.duration_ms = max(0, duration)
        self.waveform.set_duration(self.duration_ms)
        self.start_box.setMaximum(max(0, duration - 1000))
        self.length_box.setMaximum(max(1000, duration))
        if self.start_box.value() + self.length_box.value() > max(1000, duration):
            self.length_box.setValue(max(1000, duration - self.start_box.value()))
        self._sync_waveform_range()

    def _sync_cursor(self, position: int) -> None:
        if self.duration_ms > 0:
            self.waveform.set_cursor(position / self.duration_ms)

    def _waveform_range_changed(self, start_ratio: float, end_ratio: float) -> None:
        if self.duration_ms <= 0:
            return
        min_length_ms = 1000
        start_ms = int(start_ratio * self.duration_ms)
        end_ms = int(end_ratio * self.duration_ms)
        end_ms = min(self.duration_ms, max(end_ms, start_ms + min_length_ms))
        start_ms = max(0, min(start_ms, end_ms - min_length_ms))
        length_ms = max(min_length_ms, end_ms - start_ms)
        self.start_box.blockSignals(True)
        self.length_box.blockSignals(True)
        self.start_box.setValue(start_ms)
        self.length_box.setValue(length_ms)
        self.start_box.blockSignals(False)
        self.length_box.blockSignals(False)
        self.waveform.set_range(start_ms / self.duration_ms, (start_ms + length_ms) / self.duration_ms)
        self._sync_preview_state()

    def _waveform_cursor_changed(self, ratio: float) -> None:
        if self.duration_ms <= 0:
            return
        start_ms = min(int(ratio * self.duration_ms), max(0, self.duration_ms - self.length_box.value()))
        self.start_box.blockSignals(True)
        self.start_box.setValue(start_ms)
        self.start_box.blockSignals(False)
        self._sync_waveform_range()
        self._sync_preview_state()

    def _sync_play_button(self, state) -> None:
        idle_text = "Play" if not self.show_render else "Preview 5s"
        self.play_button.setText("Stop" if self.player.playbackState() == QMediaPlayer.PlayingState else idle_text)

    def play_preview(self) -> None:
        self._sync_preview_state()
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.stop()
            return
        self.player.setSource(QUrl.fromLocalFile(self.audio_path))
        self.player.setPosition(self.preview_start_ms)
        self.player.play()
        self._stop_timer.start(self.preview_length_ms)


class PreviewProgressDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setModal(True)
        self.setFixedSize(280, 72)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(0)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(True)
        self.bar.setAlignment(Qt.AlignCenter)
        self.bar.setFormat("Rendering preview... %p%")
        layout.addStretch(1)
        layout.addWidget(self.bar)
        layout.addStretch(1)

    def set_status(self, value: int, text: str) -> None:
        self.bar.setValue(value)
        self.bar.setFormat(f"{text} - %p%")


class PreviewButton(QPushButton):
    shiftClicked = Signal()

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() == Qt.LeftButton and event.modifiers() & Qt.ShiftModifier:
            self.shiftClicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Slowed + Reverb")
        self.resize(720, 420)
        self.selection: Selection | None = None
        self.thread: QThread | None = None
        self.worker: ProcessingWorker | None = None
        self.preview_thread: QThread | None = None
        self.preview_worker: PreviewRenderWorker | None = None
        self.preview_progress: PreviewProgressDialog | None = None
        self.temp_output_path: str | None = None
        self._processing_active = False
        self._render_requested = False

        self._build_ui()
        self._build_menu()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)

        self.title = QLabel("Import a song to continue")
        self.title.setAlignment(Qt.AlignCenter)
        font = QFont()
        font.setPointSize(14)
        font.setBold(True)
        self.title.setFont(font)
        self.default_title_text = "Import a song to continue"
        self.tweak_title_text = "Tweak effect parameters here"

        self.choose_button = QPushButton("Choose Song")
        self.choose_button.setFixedSize(180, 48)
        self.choose_button.clicked.connect(self.choose_song)

        self.save_button = QPushButton("Save File")
        self.save_button.setFixedSize(180, 48)
        self.save_button.clicked.connect(self.choose_save_location)
        self.save_button.hide()

        self.tweak_panel = QWidget(self)
        tweak_layout = QVBoxLayout(self.tweak_panel)
        tweak_layout.setContentsMargins(0, 0, 0, 0)
        tweak_layout.setSpacing(8)

        self.slow_button = QPushButton("Slowed Down Control")
        self.slow_button.setFixedSize(160, 40)
        self.slow_button.clicked.connect(self.open_slow_dialog)

        self.reverb_button = QPushButton("Reverb Control")
        self.reverb_button.setFixedSize(160, 40)
        self.reverb_button.clicked.connect(self.open_reverb_dialog)

        tweak_buttons = QHBoxLayout()
        tweak_buttons.setSpacing(10)
        tweak_buttons.addWidget(self.slow_button)
        tweak_buttons.addWidget(self.reverb_button)

        self.next_button = QPushButton("Next")
        self.next_button.setFixedSize(92, 28)
        self.next_button.clicked.connect(self._maybe_start_render)
        self.next_button.setEnabled(False)

        self.preview_button = PreviewButton("Preview")
        self.preview_button.setFixedSize(92, 28)
        self.preview_button.clicked.connect(self.open_preview_dialog)
        self.preview_button.shiftClicked.connect(self.preview_5s)

        next_row = QHBoxLayout()
        next_row.addStretch(1)
        next_row.addWidget(self.preview_button)
        next_row.addWidget(self.next_button)
        next_row.addStretch(1)

        tweak_layout.addLayout(tweak_buttons)
        tweak_layout.addLayout(next_row)
        self.tweak_panel.hide()

        self.stop_button = QPushButton("Stop")
        self.stop_button.setFixedSize(180, 40)
        self.stop_button.clicked.connect(self.stop_processing)
        self.stop_button.hide()

        self.progress_message = QLabel("")
        self.progress_message.setAlignment(Qt.AlignCenter)
        progress_font = QFont()
        progress_font.setPointSize(11)
        progress_font.setBold(True)
        self.progress_message.setFont(progress_font)
        self.progress_message.hide()

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(320)
        self.progress.hide()
        self.progress.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.progress.setFormat("%p%")

        content = QWidget(self)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(14)
        content_layout.addWidget(self.title, alignment=Qt.AlignCenter)
        content_layout.addWidget(self.choose_button, alignment=Qt.AlignCenter)
        content_layout.addWidget(self.tweak_panel, alignment=Qt.AlignCenter)
        content_layout.addWidget(self.save_button, alignment=Qt.AlignCenter)
        content_layout.addWidget(self.progress_message, alignment=Qt.AlignCenter)
        content_layout.addWidget(self.progress, alignment=Qt.AlignCenter)
        content_layout.addWidget(self.stop_button, alignment=Qt.AlignCenter)
        content_layout.addStretch(1)

        central_layout.addStretch(1)
        central_layout.addWidget(content, alignment=Qt.AlignCenter)
        central_layout.addStretch(1)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_action = QAction("Open Song...", self)
        open_action.triggered.connect(self.choose_song)
        file_menu.addAction(open_action)
        file_menu.addSeparator()
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        help_menu = self.menuBar().addMenu("&Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def choose_song(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a song",
            "",
            "Audio Files (*.mp3 *.wav *.flac *.m4a *.aac *.ogg);;All Files (*.*)",
        )
        if not path:
            return

        self.temp_output_path = os.path.join(
            tempfile.gettempdir(),
            f"slowed_reverb_{uuid.uuid4().hex}.wav",
        )
        self.selection = Selection(path, self.temp_output_path)
        self.selection.slow_confirmed = False
        self.selection.reverb_confirmed = False
        self.title.setText(self.tweak_title_text)
        self.choose_button.hide()
        self.save_button.hide()
        self.tweak_panel.show()
        self.next_button.setEnabled(False)
        self.progress_message.hide()
        self.stop_button.hide()
        self.preview_button.show()
        self._render_requested = False

    def _start_render(self) -> None:
        self.tweak_panel.hide()
        self.preview_button.hide()
        self.title.setText(self.default_title_text)
        self.choose_button.hide()
        self.save_button.hide()
        self.stop_button.show()
        self.stop_button.setEnabled(True)
        self.progress.setValue(0)
        self.progress.show()
        self.progress_message.setText("Cooking a slowed + reverb version...")
        self.progress_message.show()
        self._processing_active = True
        self.start_processing()

    def start_processing(self) -> None:
        assert self.selection is not None
        self.thread = QThread(self)
        self.worker = ProcessingWorker(
            self.selection.input_path,
            self.selection.temp_output_path,
            self.selection.target_rate,
            self.selection.reverb_mix,
            self.selection.reverb_decay,
            self.selection.reverb_brightness,
            self.selection.reverb_predelay_ms,
            self.selection.reverb_diffusion,
        )
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.processing_finished)
        self.worker.failed.connect(self.processing_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def processing_finished(self, output_path: str) -> None:
        self._processing_active = False
        self._render_requested = False
        self.progress.hide()
        self.progress_message.setText("Your track is ready!")
        self.progress_message.show()
        self.title.setText(self.default_title_text)
        self.stop_button.hide()
        self.save_button.show()
        self.preview_button.show()
        self.stop_button.setEnabled(True)
        QMessageBox.information(self, "Done", "The audio is ready. Choose a save location next.")

    def processing_failed(self, error: str) -> None:
        self._processing_active = False
        self._render_requested = False
        self.progress.hide()
        self.progress_message.hide()
        self.title.setText(self.default_title_text)
        self.stop_button.hide()
        self.stop_button.setEnabled(True)
        self.choose_button.show()
        self.save_button.hide()
        self.tweak_panel.hide()
        if "Processing cancelled." in error:
            QMessageBox.information(self, "Stopped", "Processing was cancelled.")
        else:
            QMessageBox.critical(self, "Error", error)

    def choose_save_location(self) -> None:
        if not self.temp_output_path or not os.path.exists(self.temp_output_path):
            QMessageBox.critical(self, "Error", "No rendered audio file is available to save.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save slowed + reverb audio",
            "",
            "WAV Files (*.wav);;All Files (*.*)",
        )
        if not path:
            return

        if not path.lower().endswith(".wav"):
            path += ".wav"

        try:
            shutil.copyfile(self.temp_output_path, path)
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))
            return

        self.save_button.hide()
        self.choose_button.show()
        self.progress_message.hide()
        self.preview_button.show()
        QMessageBox.information(self, "Saved", f"File saved to:\n{path}")

    def stop_processing(self) -> None:
        if not self._processing_active or self.worker is None:
            return
        self.worker.cancel()
        self.stop_button.setEnabled(False)
        self.progress_message.setText("Stopping...")
        self.progress.setValue(min(self.progress.value(), 99))

    def open_slow_dialog(self) -> None:
        if self.selection is None:
            return
        dialog = SlowDownDialog(self, self.selection.target_rate)
        if dialog.exec() == QDialog.Accepted:
            self.selection.target_rate = dialog.rate()
            self.selection.pitch_semitones = dialog.pitch_semitones()
            self.selection.cents = dialog.cents()
            self.selection.slow_confirmed = True
            self._update_next_button_state()

    def open_reverb_dialog(self) -> None:
        if self.selection is None:
            return
        dialog = ReverbDialog(self, self.selection.reverb_mix)
        if dialog.exec() == QDialog.Accepted:
            self.selection.reverb_mix = dialog.mix()
            self.selection.reverb_decay = dialog.decay()
            self.selection.reverb_predelay_ms = dialog.predelay()
            self.selection.reverb_brightness = dialog.brightness()
            self.selection.reverb_diffusion = dialog.diffusion()
            self.selection.reverb_confirmed = True
            self._update_next_button_state()

    def preview_5s(self) -> None:
        if self.selection is None:
            QMessageBox.information(self, "Preview", "Choose a song first.")
            return
        self._run_preview_render(advanced=False, start_ms=0, duration_ms=5000)

    def open_preview_dialog(self) -> None:
        if self.selection is None:
            QMessageBox.information(self, "Preview", "Choose a song first.")
            return
        dialog = PreviewDialog(self, self.selection.input_path)
        dialog.renderRequested.connect(lambda start, length: (dialog.close(), self._run_preview_render(advanced=False, start_ms=start, duration_ms=length)))
        dialog.exec()

    def _run_preview_render(self, advanced: bool, start_ms: float = 0, duration_ms: float = -1) -> None:
        assert self.selection is not None
        preview_path = os.path.join(tempfile.gettempdir(), f"preview_{uuid.uuid4().hex}.wav")
        self.preview_progress = PreviewProgressDialog(self)
        self.preview_progress.show()

        self.preview_thread = QThread(self)
        self.preview_worker = PreviewRenderWorker(self.selection.input_path, preview_path, self.selection, start_ms, duration_ms)
        self.preview_worker.moveToThread(self.preview_thread)

        self.preview_worker.progress.connect(lambda value, stage: self.preview_progress and self.preview_progress.set_status(value, stage))

        def finish(path: str) -> None:
            if self.preview_progress is not None:
                self.preview_progress.set_status(100, "Preview ready")
                self.preview_progress.close()
            if self.preview_thread is not None:
                self.preview_thread.quit()
            dialog = PreviewDialog(self, path, show_render=False)
            if not advanced:
                dialog.length_box.setValue(dialog.duration_ms)
                dialog.play_preview()
            dialog.exec()
            self.preview_worker = None
            self.preview_thread = None
            self.preview_progress = None

        def fail(error: str) -> None:
            if self.preview_progress is not None:
                self.preview_progress.close()
            if self.preview_thread is not None:
                self.preview_thread.quit()
            QMessageBox.critical(self, "Preview Failed", error)
            self.preview_worker = None
            self.preview_thread = None
            self.preview_progress = None

        self.preview_worker.finished.connect(finish)
        self.preview_worker.failed.connect(fail)
        self.preview_thread.started.connect(self.preview_worker.run)
        self.preview_thread.start()

    def update_progress(self, value: int, stage: str) -> None:
        self.progress.setValue(value)
        self.progress_message.setText(stage)

    def _update_next_button_state(self) -> None:
        if self.selection and self.selection.slow_confirmed and self.selection.reverb_confirmed:
            self.next_button.setEnabled(True)

    def _maybe_start_render(self) -> None:
        if not self._render_requested:
            self._render_requested = True
            self._start_render()

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Slowed + Reverb",
            "A simple tool to create slowed and reverb versions of your favorite songs.\n\nBuilt with Python, PySide6, and librosa.",
        )


if __name__ == "__main__":
    import sys

    app = QApplication(sys.argv)
    ensure_ffmpeg()
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
