"""
Play a WAV file while animating the KWS model output from run_model_on_wav.py,
so you can hear the audio and check the predictions against it.

Three panels share a scrolling time axis, with a playback cursor:
  1. waveform
  2. predicted label per window (y axis = class name)
  3. per-class softmax probabilities
Each window's prediction is plotted at the window's centre (start + 0.5 s).
If a ground-truth CSV is available (from make_test_wav.py or
audacity_labels_to_truth.py), the true clip spans are shaded on the waveform
and drawn as a band on the true label's row, so a correct prediction is the
line running through the band. 'ignore' spans are shaded grey on the waveform.
If a detections CSV is available (from score_results.py), each smoothed
detection is drawn as a triangle on its label's row: green for a hit, red for
a false accept / substitution / duplicate, grey if inside an 'ignore' span or on
a keyword said right after another (a close keyword: not scored, see
score_results.py; its truth band is drawn like any keyword's).

Sync: the sounddevice output callback hands the sound card one block at a time and notes
when the host says that block will reach the speakers. The animation works out how far into
the block being heard playback is, so the cursor follows what is actually heard, moves on
every frame (not in block-sized steps), and can't drift from it.

Speed: each frame redraws only the data around the visible span, and draws the span bands as
one collection per axis (see ResultsView), about 25 ms a frame on a Retina display, so
playback scrolls at up to ~40 fps. Most of what's left is text.

Controls: space pause/resume, left/right seek 1 s, click a plot to seek, home restart,
up/down previous/next segment (reels).

Public eval set (--public VERSION): the public val set is 71 hours, so instead of a recording this
plays a reel of it (public_reel.py): a few minutes of hits, misses, false accepts and quiet stretches
from every source, cut from the version's own results at val's 100 FA/hour budget threshold. Every
public val snapshot logs one to its MLflow run (reel/), and that's what plays. Any reel option
(--minutes, --sources, --events, --budget, --threshold, --seed) builds a new one instead, from the
per-window results in eval_recordings_public/val/ (they must be that version's). A reel has a
<stem>_segments.csv: the status line then also says what the segment is and where it came from,
the gaps between segments are greyed out, and up/down jump between segments.

Usage:
    python EvalScripts/view_results.py -w capture.wav     # reads capture.csv (+ capture_truth.csv, capture_detections.csv if present)
    python EvalScripts/view_results.py -w capture.wav -r results.csv -t truth.csv -d detections.csv --span 10
    python EvalScripts/view_results.py --public v11                                  # v11's logged reel
    python EvalScripts/view_results.py --public v11 --sources ami --events miss,hit  # a new one

Requirements:
    pip install numpy matplotlib sounddevice
"""

import argparse
import collections
import csv
import pathlib
import sys
import threading
import time
import wave
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba

WINDOW_LEN_S = 1.0
ENVELOPE_BIN_S = 0.01   # waveform drawn as a min/max envelope per 10 ms
FRAME_INTERVAL_MS = 16  # ~60 fps, if a frame draws in time (see ResultsView)
VIEW_MARGIN_S = 1.0     # data drawn this far either side of the visible span
SEEK_STEP_S = 1.0

# Samples per audio callback. With the default (0, let the host choose), CoreAudio
# asks for ~14 samples per callback at 16 kHz, i.e. >1000 Python callbacks/s. Each
# needs the GIL, which the main thread holds while matplotlib redraws (~20-30 ms
# per frame), so callbacks are missed and ~20% of the audio is dropped (garbled
# playback). 1024 samples = 64 ms per callback leaves plenty of headroom, and
# Player.time() interpolates within a block, so the cursor still moves smoothly.
AUDIO_BLOCKSIZE = 1024

HELP_TEXT = "space: pause/resume    ←/→: seek 1 s    click: seek    home: restart"
SEGMENT_HELP_TEXT = "    ↑/↓: previous/next segment"
GAP_COLOUR = "0.88"   # between a reel's segments

IGNORE_LABEL = "ignore"
DETECTION_COLOURS = {"hit": "tab:green", "ignored": "0.6"}   # anything else: false accept (red)


@dataclass
class Results:
    labels: list          # class names, in model output order
    start_s: np.ndarray
    end_s: np.ndarray
    label_idx: np.ndarray
    probs: np.ndarray     # (n_windows, n_labels)

    @property
    def centre_s(self):
        return self.start_s + WINDOW_LEN_S / 2


def load_wav(path):
    """Returns (float32 samples in [-1, 1), sample rate). Multi-channel files use channel 0."""
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        channels = wav.getnchannels()
        raw = wav.readframes(wav.getnframes())
    if sample_width != 2:
        sys.exit(f"{path}: only 16-bit PCM is supported, got {sample_width * 8}-bit")
    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)[:, 0]
    return samples.astype(np.float32) / 32768.0, sample_rate


def load_results(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        prob_cols = [c for c in reader.fieldnames if c.startswith("p_")]
        rows = list(reader)
    if not rows:
        sys.exit(f"{path}: no result rows")
    return Results(
        labels=[c[len("p_"):] for c in prob_cols],
        start_s=np.array([float(r["start_s"]) for r in rows]),
        end_s=np.array([float(r["end_s"]) for r in rows]),
        label_idx=np.array([int(r["label_idx"]) for r in rows]),
        probs=np.array([[float(r[c]) for c in prob_cols] for r in rows]),
    )


def load_truth(path):
    """Returns a list of (start_s, end_s, label)."""
    with open(path, newline="") as f:
        return [(float(r["start_s"]), float(r["end_s"]), r["label"]) for r in csv.DictReader(f)]


def load_detections(path):
    """Returns a list of (time_s, label, outcome)."""
    with open(path, newline="") as f:
        return [(float(r["time_s"]), r["label"], r["outcome"]) for r in csv.DictReader(f)]


def load_segments(path):
    """A reel's segments (public_reel.py), each a dict with reel_start_s / reel_end_s as floats and
    a 'title' line."""
    import public_reel
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["segment"] = int(r["segment"])
        for k in ("reel_start_s", "reel_end_s", "rec_start_s"):
            r[k] = float(r[k])
        r["title"] = public_reel.segment_title(r)
    return rows


def with_breaks(x, *ys):
    """x and ys with a NaN row wherever x jumps by more than two strides (the gaps between a reel's
    segments), so lines aren't drawn across a gap."""
    if len(x) < 3:
        return (x, *ys)
    steps = np.diff(x)
    cut = np.where(steps > 2 * np.median(steps))[0] + 1
    return (np.insert(np.asarray(x, dtype=float), cut, np.nan),
            *[np.insert(np.asarray(y, dtype=float), cut, np.nan, axis=0) for y in ys])


def span_verts(start_s, end_s):
    """A full-height band from start_s to end_s, for a collection with the axes' x-axis transform
    (x in data, y in axes coordinates)."""
    return [(start_s, 0), (end_s, 0), (end_s, 1), (start_s, 1)]


class ResultsView:
    """The figure. draw_at(t) updates it for playback time t; it knows nothing
    about audio, so it can be driven by the player or rendered headless.

    Speed: matplotlib draws every point of an artist on every frame, even off-screen, and each
    artist has its own overhead. So the per-window data (waveform, label line and points,
    probability lines) is re-sliced every frame to just around the visible span, and the many
    span bands (truth, a reel's gaps) are one collection per axis instead of one patch each."""

    def __init__(self, signal, sample_rate, results, truth=None, span_s=6.0, detections=None, segments=None):
        self.results = results
        self.truth = truth or []
        self.segments = segments or []
        self.span_s = span_s
        self.duration_s = len(signal) / sample_rate
        self.centres = results.centre_s

        n_labels = len(results.labels)
        cmap = matplotlib.colormaps["tab10"]
        colours = [cmap(k % 10) for k in range(n_labels)]

        self.fig, (self.ax_wave, self.ax_label, self.ax_prob) = plt.subplots(
            3, 1, sharex=True, figsize=(13, 8), height_ratios=[1, 1.4, 1.2]
        )
        axes = (self.ax_wave, self.ax_label, self.ax_prob)

        # 1. Waveform envelope (sliced in draw_at)
        bin_len = max(1, round(ENVELOPE_BIN_S * sample_rate))
        n_bins = len(signal) // bin_len
        binned = signal[: n_bins * bin_len].reshape(n_bins, bin_len)
        self.env_t = (np.arange(n_bins) + 0.5) * bin_len / sample_rate
        self.env_lo, self.env_hi = binned.min(axis=1), binned.max(axis=1)
        self.wave = PolyCollection([], facecolors="0.3", linewidths=0)
        self.ax_wave.add_collection(self.wave, autolim=False)
        self.ax_wave.set_ylim(-1, 1)
        self.ax_wave.set_ylabel("amplitude")

        # 2. Predicted label, with truth bands on each clip's true-label row
        wave_bands, wave_colours, rows, row_colours = [], [], [], []
        for start_s, end_s, label in self.truth:
            if label == IGNORE_LABEL:
                wave_bands.append(span_verts(start_s, end_s))
                wave_colours.append(to_rgba("0.5", 0.25))
                continue
            if label not in results.labels:
                print(f"[warn] truth label '{label}' is not a model label, not drawn")
                continue
            k = results.labels.index(label)
            wave_bands.append(span_verts(start_s, end_s))
            wave_colours.append(to_rgba(colours[k], 0.2))
            rows.append([(start_s, k - 0.4), (end_s, k - 0.4), (end_s, k + 0.4), (start_s, k + 0.4)])
            row_colours.append(to_rgba(colours[k], 0.3))
        if wave_bands:
            self.ax_wave.add_collection(PolyCollection(
                wave_bands, facecolors=wave_colours, linewidths=0, transform=self.ax_wave.get_xaxis_transform()),
                autolim=False)
        if rows:
            self.ax_label.add_collection(PolyCollection(rows, facecolors=row_colours, linewidths=0), autolim=False)

        self.x_lines, self.idx_lines, self.prob_lines_y = with_breaks(self.centres, results.label_idx, results.probs)
        # Ascending with the NaN breaks, for searchsorted
        self.x_key = np.fmax.accumulate(np.where(np.isnan(self.x_lines), -np.inf, self.x_lines))
        self.step_line = self.ax_label.plot([], [], drawstyle="steps-mid", color="k", lw=1.5)[0]
        self.point_colours = np.array([colours[k] for k in results.label_idx])
        self.points = self.ax_label.scatter([], [], s=12, zorder=3)
        dets = [d for d in (detections or []) if d[1] in results.labels]
        if dets:
            self.ax_label.scatter(
                [t for t, _, _ in dets], [results.labels.index(label) for _, label, _ in dets],
                marker="v", s=110, zorder=4, edgecolors="k", linewidths=0.8,
                c=[DETECTION_COLOURS.get(outcome, "tab:red") for _, _, outcome in dets],
            )
        self.ax_label.set_yticks(range(n_labels), results.labels)
        self.ax_label.set_ylim(n_labels - 0.5, -0.5)   # first label at the top
        self.ax_label.set_ylabel("predicted label")
        self.ax_label.grid(axis="y", alpha=0.3)

        # 3. Per-class probabilities
        self.prob_lines = [self.ax_prob.plot([], [], color=colours[k], lw=1.2)[0] for k in range(n_labels)]
        if len(self.segments) > 1:
            gaps = [span_verts(a["reel_end_s"], b["reel_start_s"]) for a, b in zip(self.segments, self.segments[1:])]
            for ax in axes:
                ax.add_collection(PolyCollection(gaps, facecolors=GAP_COLOUR, linewidths=0, zorder=0,
                                                 transform=ax.get_xaxis_transform()), autolim=False)
        self.ax_prob.set_ylim(-0.02, 1.02)
        self.ax_prob.set_ylabel("probability")
        self.ax_prob.set_xlabel("time (s), windows plotted at their centre")
        # Labels passed explicitly: matplotlib hides auto-collected labels that
        # start with '_', which would drop '_background_noise_'
        self.ax_prob.legend(self.prob_lines, results.labels, loc="upper left", ncol=n_labels, fontsize="small")
        self.ax_prob.grid(alpha=0.3)

        self.cursors = [ax.axvline(0, color="red", lw=1.2, zorder=5) for ax in axes]
        self.status = self.fig.suptitle("", family="monospace", fontsize=10 if self.segments else 11)
        help_text = HELP_TEXT + (SEGMENT_HELP_TEXT if self.segments else "")
        self.fig.text(0.5, 0.01, help_text, ha="center", fontsize=9, color="0.4")
        self.fig.tight_layout(rect=(0, 0.03, 1, 0.95 if self.segments else 0.97))

    def show_data(self, lo, hi):
        """Puts the data between times lo and hi (plus a point either side) into the artists."""
        i0, i1 = np.searchsorted(self.env_t, [lo, hi])
        t, top, bottom = self.env_t[i0:i1], self.env_hi[i0:i1], self.env_lo[i0:i1]
        self.wave.set_verts([np.column_stack([np.concatenate([t, t[::-1]]), np.concatenate([top, bottom[::-1]])])]
                            if i1 > i0 else [])
        j0, j1 = np.searchsorted(self.x_key, [lo, hi])
        j0, j1 = max(0, j0 - 1), min(len(self.x_lines), j1 + 1)
        x = self.x_lines[j0:j1]
        self.step_line.set_data(x, self.idx_lines[j0:j1])
        for k, line in enumerate(self.prob_lines):
            line.set_data(x, self.prob_lines_y[j0:j1, k])
        p0, p1 = np.searchsorted(self.centres, [lo, hi])
        self.points.set_offsets(np.column_stack([self.centres[p0:p1], self.results.label_idx[p0:p1]]))
        self.points.set_facecolor(self.point_colours[p0:p1])

    def window_at(self, t):
        """Index of the window whose centre is nearest t."""
        i = int(np.searchsorted(self.centres, t))
        if i == 0:
            return 0
        if i == len(self.centres):
            return i - 1
        return i if self.centres[i] - t < t - self.centres[i - 1] else i - 1

    def segment_at(self, t):
        """The segment playing at t, or the next one if t is in a gap."""
        for s in self.segments:
            if t < s["reel_end_s"]:
                return s
        return self.segments[-1] if self.segments else None

    def next_segment_start(self, t):
        later = [s["reel_start_s"] for s in self.segments if s["reel_start_s"] > t + 0.05]
        return later[0] if later else t

    def previous_segment_start(self, t):
        """The current segment's start, or the previous one's if t is within 1 s of it."""
        starts = [s["reel_start_s"] for s in self.segments if s["reel_start_s"] <= t - 1.0]
        return starts[-1] if starts else 0.0

    def truth_at(self, t):
        for start_s, end_s, label in self.truth:
            if start_s <= t < end_s:
                return label
        return "-"

    def draw_at(self, t):
        for cursor in self.cursors:
            cursor.set_xdata([t, t])
        lo, hi = t - self.span_s / 2, t + self.span_s / 2
        self.ax_wave.set_xlim(lo, hi)
        self.show_data(lo - VIEW_MARGIN_S, hi + VIEW_MARGIN_S)

        r = self.results
        i = self.window_at(t)
        k = r.label_idx[i]
        status = (
            f"t = {t:6.2f} / {self.duration_s:.2f} s  |  window {r.start_s[i]:.2f}–{r.end_s[i]:.2f} s"
            f" → {r.labels[k]} (p={r.probs[i, k]:.2f})"
        )
        if self.truth:
            status += f"  |  truth: {self.truth_at(t)}"
        s = self.segment_at(t)
        if s:
            where = f"{s['recording']} @ {s['rec_start_s'] + max(0.0, t - s['reel_start_s']):.1f} s"
            status += f"\n{s['title']}  [{where}]"
        self.status.set_text(status)


class Player:
    """Plays a mono float signal through sounddevice. The output callback owns
    the playback position, so time() reflects what has actually been sent to
    the sound card.

    Each callback hands over a whole block (AUDIO_BLOCKSIZE samples, 64 ms), so the position
    only moves in 64 ms steps; time() instead works out how far into the block being heard
    playback is, from when the host says each block reaches the speakers. That keeps the
    cursor (and the scrolling) smooth at any frame rate."""

    def __init__(self, signal, sample_rate):
        self.signal = signal
        self.sample_rate = sample_rate
        self.pos = 0
        self.paused = False
        self.lock = threading.Lock()
        # (time.monotonic() when the block reaches the speakers, its first sample, real samples in it)
        self.blocks = collections.deque(maxlen=64)
        self.stream = sd.OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32", callback=self._callback,
            blocksize=AUDIO_BLOCKSIZE,
        )
        self.latency = self.stream.latency

    def _callback(self, outdata, frames, time_info, status):
        now = time.monotonic()
        # How far ahead of now this block will be heard: the host's DAC time if it gives one
        ahead = time_info.outputBufferDacTime - time_info.currentTime
        if not 0.0 <= ahead < 1.0:
            ahead = self.latency
        with self.lock:
            start = self.pos
            chunk = self.signal[0:0] if self.paused else self.signal[self.pos : self.pos + frames]
            self.pos += len(chunk)
            self.blocks.append((now + ahead, start, len(chunk)))
        outdata[: len(chunk), 0] = chunk
        outdata[len(chunk) :] = 0

    @property
    def duration_s(self):
        return len(self.signal) / self.sample_rate

    def time(self):
        """Playback time in seconds of the audio currently being heard: the newest block that has
        reached the speakers, plus how long it has been playing (up to its real samples, so a
        pause or the end holds the cursor where the sound stops). Paused with nothing left to
        hear, it's the seek position, so seeking while paused moves the cursor at once."""
        now = time.monotonic()
        with self.lock:
            blocks = list(self.blocks)
            audible = any(n and dac + n / self.sample_rate > now for dac, _, n in blocks)
            heard = next((i for i in range(len(blocks) - 1, -1, -1) if blocks[i][0] <= now), None)
            if self.paused and not audible:
                pos = self.pos
            elif heard is None:   # nothing has reached the speakers yet
                pos = blocks[0][1] if blocks else self.pos
            elif blocks[heard][2]:
                dac, start, n = blocks[heard]
                pos = start + min(n, (now - dac) * self.sample_rate)
            else:
                # Silence (just resumed, or past the end): wait where the sound starts again
                pos = next((start for _, start, n in blocks[heard + 1:] if n), self.pos)
        return min(max(pos / self.sample_rate, 0.0), self.duration_s)

    def seek(self, t):
        with self.lock:
            self.pos = int(min(max(t, 0.0), self.duration_s) * self.sample_rate)

    def toggle_pause(self):
        with self.lock:
            if self.paused and self.pos >= len(self.signal):
                self.pos = 0   # resuming at the end restarts
            self.paused = not self.paused

    def start(self):
        self.stream.start()

    def close(self):
        self.stream.stop()
        self.stream.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Play a WAV and animate the KWS model results from run_model_on_wav.py in sync."
    )
    parser.add_argument("-w", "--wav", help="the .wav file the model was run on (or use --public)")
    parser.add_argument(
        "-r", "--results",
        help="results CSV from run_model_on_wav.py (default: the WAV path with a .csv suffix)",
    )
    parser.add_argument(
        "-t", "--truth",
        help="ground-truth CSV from make_test_wav.py (default: <wav stem>_truth.csv if it exists)",
    )
    parser.add_argument(
        "-d", "--detections",
        help="detections CSV from score_results.py (default: <wav stem>_detections.csv if it exists)",
    )
    parser.add_argument(
        "-s", "--segments",
        help="a reel's segments CSV from public_reel.py (default: <wav stem>_segments.csv if it exists)",
    )
    parser.add_argument("--span", type=float, default=6.0, help="visible seconds (default: 6)")
    reel = parser.add_argument_group(
        "public eval set", "--public VERSION plays the reel logged with VERSION's public val snapshot; "
                           "any of the other options builds a new one (public_reel.py)")
    reel.add_argument("--public", metavar="VERSION", help="model version, e.g. v11")
    import public_reel
    public_reel.add_reel_args(reel)
    args = parser.parse_args()
    if args.public and args.wav:
        parser.error("give -w or --public, not both")
    if not args.public and not args.wav:
        parser.error("-w or --public is required")
    if not args.public and public_reel.reel_options(args):
        parser.error("the reel options need --public")
    return args


def main():
    args = parse_args()
    if args.public:
        import public_reel
        options = public_reel.reel_options(args)
        wav_path = (public_reel.build_for_version(args.public, **options) if options
                    else public_reel.logged_reel(args.public))
    else:
        wav_path = pathlib.Path(args.wav)
    results_path = pathlib.Path(args.results) if args.results else wav_path.with_suffix(".csv")

    truth_path = None
    if args.truth:
        truth_path = pathlib.Path(args.truth)
    elif wav_path.with_name(wav_path.stem + "_truth.csv").exists():
        truth_path = wav_path.with_name(wav_path.stem + "_truth.csv")

    detections_path = None
    if args.detections:
        detections_path = pathlib.Path(args.detections)
    elif wav_path.with_name(wav_path.stem + "_detections.csv").exists():
        detections_path = wav_path.with_name(wav_path.stem + "_detections.csv")

    segments_path = None
    if args.segments:
        segments_path = pathlib.Path(args.segments)
    elif wav_path.with_name(wav_path.stem + "_segments.csv").exists():
        segments_path = wav_path.with_name(wav_path.stem + "_segments.csv")

    signal, sample_rate = load_wav(wav_path)
    results = load_results(results_path)
    truth = load_truth(truth_path) if truth_path else None
    detections = load_detections(detections_path) if detections_path else None
    segments = load_segments(segments_path) if segments_path else None
    print(f"WAV {wav_path} ({len(signal) / sample_rate:.2f}s), results {results_path} ({len(results.start_s)} windows)"
          + (f", truth {truth_path}" if truth_path else "")
          + (f", detections {detections_path}" if detections_path else "")
          + (f", {len(segments)} segments" if segments else ""))
    info = None
    if segments:
        import public_reel
        info = public_reel.read_info(wav_path)
        if info:
            public_reel.print_summary(info)

    # Free up keys that matplotlib binds to its own navigation by default
    for keymap, keys in (("keymap.back", ["left"]), ("keymap.forward", ["right"]), ("keymap.home", ["home"])):
        plt.rcParams[keymap] = [k for k in plt.rcParams[keymap] if k not in keys]

    view = ResultsView(signal, sample_rate, results, truth, span_s=args.span, detections=detections,
                       segments=segments)
    if info and view.fig.canvas.manager is not None:
        import public_reel
        view.fig.canvas.manager.set_window_title(public_reel.info_title(info))
    player = Player(signal, sample_rate)

    def on_key(event):
        if event.key == " ":
            player.toggle_pause()
        elif event.key == "left":
            player.seek(player.time() - SEEK_STEP_S)
        elif event.key == "right":
            player.seek(player.time() + SEEK_STEP_S)
        elif event.key == "home":
            player.seek(0)
        elif event.key == "down" and view.segments:
            player.seek(view.next_segment_start(player.time()))
        elif event.key == "up" and view.segments:
            player.seek(view.previous_segment_start(player.time()))

    def on_click(event):
        toolbar = view.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            return   # zoom/pan tool active
        if event.button == 1 and event.inaxes is not None and event.xdata is not None:
            player.seek(event.xdata)

    def on_frame(_):
        # Start audio on the first frame, once the window is actually up
        if not player.stream.active:
            player.start()
        view.draw_at(player.time())

    view.fig.canvas.mpl_connect("key_press_event", on_key)
    view.fig.canvas.mpl_connect("button_press_event", on_click)
    anim = FuncAnimation(view.fig, on_frame, interval=FRAME_INTERVAL_MS, cache_frame_data=False)  # noqa: F841

    try:
        plt.show()
    finally:
        player.close()


if __name__ == "__main__":
    main()
