"""
Listening reel for the public eval set: a few minutes cut from one model's results on public val
(eval_recordings_public/val/, 71 hours), so you can hear how it does on each source: keywords it
caught (hits), keywords it missed, false accepts, and stretches where it rightly stayed quiet.
view_results.py plays it with the model output in sync:

    python EvalScripts/view_results.py --public v11

The reel is scored the way snapshot_eval.py scores the split, at one threshold: by default the one
val chose for the REEL_BUDGET false accept budget (100/hour, the main model comparison), so two
models' reels are at comparable operating points. Each segment is cut from its recording with some
context, and the reel's results / truth / detections are the recording's own, sliced: what you see
is what the snapshot scored (not the model re-run on the cut audio, whose windows would straddle
segments).

What goes in (about --minutes; segments are ~4 s, with GAP_S of silence between them):
  keywords       half, split evenly over the speech sources (ls, ami, swc). Within a source, hits and
                 misses in proportion to its recall at the threshold (at least one of each when it has
                 both), so each source sounds as good as it scores
  false accepts  the other half, split evenly over the sources that have any (false_accept,
                 substitution and duplicate: all count as false accepts), each picked at random, so the
                 keywords that fire most show up most. The label says which words were spoken there,
                 from the source's word timings (dataset_public/, if it's here)
  quiet          one stretch per source with no detection (QUIET_S), e.g. noise the model ignores
Keywords said right after another one (close keywords, score_results.close_keywords()) aren't
scored, as in the snapshot: they're neither hits nor misses, and a segment's label says when one is
in it. Picks are random (seeded, --seed) and segments don't overlap. Order: by source, then hits, misses,
false accepts, quiet. The counts per bucket are not the source's rates: each segment's label and
<stem>_info.json have those.

Files (<stem> = public_val_reel):
  <stem>.wav             the audio (16-bit PCM, the split's sample rate)
  <stem>.csv             per-window results, run_model_on_wav.py's columns, on the reel's time axis
  <stem>_truth.csv       keyword / ignore spans
  <stem>_detections.csv  detections at the threshold, with outcomes (score_results.py's columns)
  <stem>_segments.csv    one row per segment: where it is in the reel, what happened, and where it
                         came from (recording and time; source file and time from manifest.csv)
  <stem>_segments.txt    the same as an Audacity label track (File > Import > Labels...)
  <stem>_info.json       model, threshold, settings, and each source's recall / false accepts at it
snapshot_eval.py logs these to the run's reel/ artifacts for every public val snapshot.

Building one by hand (needs the version's per-window results in eval_recordings_public/val/, i.e.
it was the last model snapshot_eval.py scored there: see results_model.json):
    python EvalScripts/public_reel.py -v v11                                # -> eval_recordings_public/val/reels/v11/
    python EvalScripts/public_reel.py -v v11 --sources ami,swc --events miss --minutes 2
    python EvalScripts/public_reel.py -v v11 --budget 30 --seed 1
Only val: test is held back, so it gets no reel.
"""

import argparse
import csv
import datetime
import json
import pathlib
import random
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import soundfile as sf

import score_results as sr

REEL_BUDGET = 100        # FA/hour budget (snapshot_eval.FA_BUDGETS) whose val threshold the reel is at
REEL_MINUTES = 5.0
REEL_SEED = 0
REEL_SPLIT = "val"
EVENTS = ["hit", "miss", "false_accept", "quiet"]
EVENT_NAMES = {"hit": "HIT", "miss": "MISS", "false_accept": "FALSE ACCEPT", "quiet": "QUIET"}
FA_OUTCOMES = ("false_accept", "substitution", "duplicate")   # all count as false accepts
SOURCE_NAMES = {"ls": "LibriSpeech", "ami": "AMI", "swc": "Spoken Wikipedia", "musan": "MUSAN",
                "demand": "DEMAND", "soh": "Sounds of Home"}
BEFORE_S = 1.5           # context before the word, or before the window that fired
AFTER_S = 1.0            # context after the word / the detection
QUIET_S = 4.0
MIN_SEP_S = 1.0          # between two segments of the same recording
GAP_S = 0.75             # silence between segments
SOURCE_GAP_S = 1.5       # ... and between sources
FADE_S = 0.01
EST_SEGMENT_S = 3.5      # a typical segment, to work out how many fit in --minutes
HEARD_BEFORE_S = 1.2     # false accept: words spoken this long before the detection (its window + a bit)
HEARD_AFTER_S = 0.1
STAMP_NAME = "results_model.json"   # snapshot_eval.py: which model's results are in a split dir
SEGMENT_FIELDS = ["segment", "reel_start_s", "reel_end_s", "source", "event", "keyword", "p", "detail",
                  "recording", "rec_start_s", "rec_end_s", "src_file", "src_time_s"]


@dataclass
class Event:
    kind: str            # hit / miss / false_accept / quiet
    rec: int             # index into the recordings
    start_s: float       # the segment, in the recording
    end_s: float
    keyword: str = ""    # the word said (hit / miss) or the keyword that fired (false accept)
    span: tuple = None   # hit / miss: the keyword span
    det: sr.Detection = None   # hit / false accept: the detection; miss: another keyword that fired on it
    said: str = ""       # substitution false accept: the keyword that was said


def source_of(wav):
    return pathlib.Path(wav).name.split("_")[0]


def split_evenly(n, capacities):
    """n spread as evenly as possible over buckets of the given capacities."""
    counts = [0] * len(capacities)
    while n > 0:
        open_ = [i for i, c in enumerate(capacities) if counts[i] < c]
        if not open_:
            break
        for i in open_:
            if n == 0:
                break
            counts[i] += 1
            n -= 1
    return counts


def hit_miss_split(n, n_hits, n_misses):
    """(hits, misses) for n keyword segments, in proportion to the source's own hits and misses,
    with at least one of each when there are both."""
    n = min(n, n_hits + n_misses)
    if not n:
        return 0, 0
    misses = round(n * n_misses / (n_hits + n_misses))
    if n >= 2 and n_misses:
        misses = max(misses, 1)
    if n >= 2 and n_hits:
        misses = min(misses, n - 1)
    misses = min(misses, n_misses)
    hits = min(n - misses, n_hits)
    return hits, min(n - hits, n_misses)


def overlaps(event, taken):
    return any(event.rec == t.rec and event.start_s < t.end_s + MIN_SEP_S and t.start_s < event.end_s + MIN_SEP_S
               for t in taken)


def pick(candidates, n, rng, taken):
    """Up to n of the candidates at random, none overlapping a segment already taken."""
    order = list(candidates)
    rng.shuffle(order)
    out = []
    for event in order:
        if len(out) == n:
            break
        if not overlaps(event, taken):
            out.append(event)
            taken.append(event)
    return out


def averaged(probs, end_s, avg_s):
    """score_results.smooth()'s causal moving average, for every class and window (NaN before the
    first window with enough history)."""
    stride_s = float(np.median(np.diff(end_s))) if len(end_s) > 1 else sr.WINDOW_LEN_S
    n_avg = max(1, round(avg_s / stride_s))
    min_count = min(sr.MAX_MIN_COUNT, n_avg)
    csum = np.vstack([np.zeros((1, probs.shape[1])), np.cumsum(probs, axis=0)])
    i = np.arange(len(probs))
    k = np.minimum(i + 1, n_avg)
    avg = (csum[i + 1] - csum[i + 1 - k]) / k[:, None]
    avg[: min_count - 1] = np.nan
    return avg


def read_manifest(path):
    """{recording: [(start_s, end_s, src_file, src_start_s)]} from make_public_eval.py's manifest.csv."""
    pieces = {}
    if path is None or not pathlib.Path(path).exists():
        return pieces
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            pieces.setdefault(r["wav"], []).append(
                (float(r["start_s"]), float(r["end_s"]), r["src_file"], float(r["src_start_s"] or 0)))
    return pieces


def piece_at(pieces, recording, t):
    """The manifest piece (start_s, end_s, src_file, src_start_s) playing at recording time t, or None."""
    return next((p for p in pieces.get(recording, []) if p[0] <= t < p[1]), None)


def source_location(pieces, recording, t):
    """(source file, time in it) of recording time t, or ('', '')."""
    piece = piece_at(pieces, recording, t)
    return (piece[2], round(piece[3] + t - piece[0], 2)) if piece else ("", "")


def read_source_words(src_file):
    """[(start_s, end_s, word)] of a speech source file from its dataset's word timings
    (make_public_eval.py's readers), or None (noise, or dataset_public/ isn't here)."""
    import make_public_eval as mpe
    data, parts = mpe.DEFAULT_DATA_DIR, pathlib.PurePosixPath(src_file).parts
    if parts[0] == "LibriSpeech":
        return mpe.read_textgrid_words(data / "librispeech_alignments" / pathlib.Path(*parts[1:]).with_suffix(".TextGrid"))
    if parts[0] == "ami":
        words = []
        for path in sorted((data / "ami" / "ami_public_manual_1" / "words").glob(f"{parts[2]}.*.words.xml")):
            for w in ET.parse(path).getroot().iter("w"):
                if not w.get("punc") and w.get("starttime") and w.get("endtime"):
                    words.append((float(w.get("starttime")), float(w.get("endtime")), w.text or ""))
        return sorted(words) or None
    if parts[0] == "swc":
        _, words = mpe.swc_read_words(data / "swc" / "english" / parts[2] / "aligned.swc", parts[2])
        return [(w.start_s, w.end_s, w.word) for w in words if w.start_s is not None and w.end_s is not None]
    return None


def spoken_words(pieces, recording, t0, t1, cache):
    """The words spoken between recording times t0 and t1 (the source's word timings), '' if none
    are timed there, or None if there's no word timing for it."""
    piece = piece_at(pieces, recording, (t0 + t1) / 2)
    if piece is None:
        return None
    if piece[2] not in cache:
        try:
            cache[piece[2]] = read_source_words(piece[2])
        except (OSError, ValueError, ET.ParseError):
            cache[piece[2]] = None
    words = cache[piece[2]]
    if words is None:
        return None
    a, b = piece[3] + t0 - piece[0], piece[3] + t1 - piece[0]
    return " ".join(w for start_s, end_s, w in words if start_s < b and a < end_s)


def find_events(loaded, threshold, suppress_s, tolerance_s):
    """Every recording's detections at the threshold, its hit / miss spans and false accepts."""
    dets, candidates = [], {"hit": [], "miss": [], "false_accept": []}
    for i, rec in enumerate(loaded):
        d = sr.fire(rec.labels, rec.smoothed, threshold, suppress_s)
        hit = sr.match(d, rec.keyword_spans, rec.ignore_spans, tolerance_s)
        dets.append(d)
        for span, is_hit in zip(rec.keyword_spans, hit):
            if is_hit:
                det = next(x for x in d if x.outcome == "hit" and x.label == span[2]
                           and span[0] <= x.time_s <= span[1] + tolerance_s)
                end_s = max(span[1], det.time_s) + AFTER_S
                candidates["hit"].append(Event("hit", i, span[0] - BEFORE_S, end_s, span[2], span, det))
            else:
                end_s = span[1] + tolerance_s
                instead = next((x for x in d if x.outcome == "substitution" and span[0] <= x.time_s <= end_s), None)
                candidates["miss"].append(Event("miss", i, span[0] - BEFORE_S, end_s, span[2], span, instead))
        for det in d:
            if det.outcome in FA_OUTCOMES:
                said = next((s[2] for s in rec.keyword_spans if s[2] != det.label
                             and s[0] <= det.time_s <= s[1] + tolerance_s), "") if det.outcome == "substitution" else ""
                candidates["false_accept"].append(Event(
                    "false_accept", i, det.time_s - sr.WINDOW_LEN_S - BEFORE_S, det.time_s + AFTER_S, det.label,
                    det=det, said=said))
    for kind in candidates:
        for e in candidates[kind]:
            e.start_s, e.end_s = max(0.0, e.start_s), min(loaded[e.rec].duration_s, e.end_s)
    return dets, candidates


def source_summary(recordings, loaded, dets, candidates):
    """Each source's keyword spans, hits, false accepts and negative minutes at the threshold."""
    import snapshot_eval as se
    present = {source_of(w) for w in recordings}
    out = {s: {"keyword_spans": 0, "hits": 0, "false_accepts": 0, "negative_min": 0.0}
           for s in se.PUBLIC_SOURCES if s in present}
    for i, wav in enumerate(recordings):
        s = out.setdefault(source_of(wav), {"keyword_spans": 0, "hits": 0, "false_accepts": 0, "negative_min": 0.0})
        rec = loaded[i]
        s["keyword_spans"] += len(rec.keyword_spans)
        s["negative_min"] += sr.negative_duration_s(rec.duration_s, rec.keyword_spans + rec.ignore_spans) / 60
    for e in candidates["hit"]:
        out[source_of(recordings[e.rec])]["hits"] += 1
    for e in candidates["false_accept"]:
        out[source_of(recordings[e.rec])]["false_accepts"] += 1
    for s in out.values():
        s["recall"] = round(s["hits"] / s["keyword_spans"], 4) if s["keyword_spans"] else None
        s["fa_per_hour"] = round(60 * s["false_accepts"] / s["negative_min"], 2) if s["negative_min"] else None
        s["negative_min"] = round(s["negative_min"], 2)
    return out


def pick_quiet(idx, loaded, dets, rng, taken, tries=300):
    """A QUIET_S stretch of negative audio with no detection, from one of the recordings idx."""
    for _ in range(tries):
        i = rng.choice(idx)
        rec = loaded[i]
        if rec.duration_s < QUIET_S + 2 * sr.WINDOW_LEN_S:
            continue
        start_s = rng.uniform(sr.WINDOW_LEN_S, rec.duration_s - QUIET_S)
        event = Event("quiet", i, start_s, start_s + QUIET_S)
        lo, hi = start_s - sr.WINDOW_LEN_S, event.end_s + AFTER_S
        if any(s[0] < hi and lo < s[1] for s in rec.keyword_spans + rec.ignore_spans):
            continue
        if any(start_s <= d.time_s <= hi for d in dets[i]) or overlaps(event, taken):
            continue
        taken.append(event)
        return event
    return None


def plan(recordings, loaded, dets, candidates, minutes, rng, sources=None, events=None):
    """The reel's events, in reel order."""
    import snapshot_eval as se
    order = [s for s in se.PUBLIC_SOURCES if sources is None or s in sources]
    events = set(events or EVENTS)
    present = {source_of(w) for w in recordings}
    by_source = {kind: {s: [e for e in cands if source_of(recordings[e.rec]) == s] for s in order}
                 for kind, cands in candidates.items()}
    n_total = max(1, round(minutes * 60 / (EST_SEGMENT_S + GAP_S)))
    n_quiet = sum(1 for s in order if s in present) if "quiet" in events else 0
    rest = max(0, n_total - n_quiet)
    kw_events = events & {"hit", "miss"}
    n_fa = 0 if "false_accept" not in events else (rest if not kw_events else rest // 2)
    n_kw = rest - n_fa if kw_events else 0

    taken, chosen = [], {s: [] for s in order}
    kw_sources = [s for s in order if s in se.SPEECH_SOURCES]
    caps = [sum(len(by_source[k][s]) for k in kw_events) for s in kw_sources]
    for s, n in zip(kw_sources, split_evenly(n_kw, caps)):
        n_hits, n_misses = len(by_source["hit"][s]), len(by_source["miss"][s])
        if kw_events == {"hit"}:
            want = {"hit": n}
        elif kw_events == {"miss"}:
            want = {"miss": n}
        else:
            want = dict(zip(("hit", "miss"), hit_miss_split(n, n_hits, n_misses)))
        for kind in ("hit", "miss"):
            chosen[s] += pick(by_source[kind][s], want.get(kind, 0), rng, taken)
    caps = [len(by_source["false_accept"][s]) for s in order]
    for s, n in zip(order, split_evenly(n_fa, caps)):
        chosen[s] += pick(by_source["false_accept"][s], n, rng, taken)
    if n_quiet:
        quiet_sources = [s for s in order if s in present]
        per_source = split_evenly(n_total, [n_total] * len(quiet_sources)) if events == {"quiet"} else [1] * len(quiet_sources)
        for s, n in zip(quiet_sources, per_source):
            idx = [i for i, w in enumerate(recordings) if source_of(w) == s]
            for _ in range(n):
                event = pick_quiet(idx, loaded, dets, rng, taken)
                if event:
                    chosen[s].append(event)
    rank = {k: n for n, k in enumerate(EVENTS)}
    return [e for s in order for e in sorted(chosen[s], key=lambda e: (rank[e.kind], e.rec, e.start_s))]


def load_window_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def describe(event, rows, labels, avg_s, threshold, rec_dets, suppress_s):
    """(p, detail) of one segment. p: the detection's (hit, false accept), the highest averaged
    p of the keyword said (miss), or of any keyword (quiet)."""
    end_s = np.array([float(r["end_s"]) for r in rows])
    probs = np.array([[float(r[f"p_{label}"]) for label in labels] for r in rows])
    avg = averaged(probs, end_s, avg_s)
    if event.kind == "hit":
        d = event.det
        lag = round(d.time_s - event.span[1], 1) + 0.0
        when = f"{lag:.1f} s after the word" if lag >= 0 else f"{-lag:.1f} s before the word ended"
        return d.p, f"p {d.p:.2f}, fired {when}"
    if event.kind == "false_accept":
        d = event.det
        if d.outcome == "substitution":
            return d.p, f"p {d.p:.2f}, the word said was '{event.said or '?'}' (substitution)"
        if d.outcome == "duplicate":
            return d.p, f"p {d.p:.2f}, a second detection of one word (duplicate)"
        return d.p, f"p {d.p:.2f}"
    lo = event.span[0] if event.kind == "miss" else event.start_s
    inside = (end_s >= lo) & (end_s <= event.end_s) & ~np.isnan(avg[:, 0])
    if not inside.any():
        return float("nan"), "no model windows here"
    if event.kind == "miss":
        k = labels.index(event.keyword)
        best = float(avg[inside, k].max())
        over = inside & (avg[:, k] >= threshold)
        if over.any():
            # It got over the threshold, so a detection just before held it back (suppress_s)
            t = float(end_s[over][0])
            before = [d for d in rec_dets if t - suppress_s < d.time_s <= t]
            if before:
                d = before[-1]
                if d.label == event.keyword and d.outcome == "hit":
                    return best, (f"averaged p({event.keyword}) reached {best:.2f}, but that detection was the hit "
                                  f"of another '{event.keyword}' just before (one detection per {suppress_s:g} s)")
                return best, (f"averaged p({event.keyword}) reached {best:.2f}, but '{d.label}' fired "
                              f"{t - d.time_s:.1f} s earlier ({d.outcome.replace('_', ' ')}) and detections "
                              f"are at least {suppress_s:g} s apart")
        winner = labels[int(np.argmax(avg[inside].mean(axis=0)))]
        shown = f"{best:.3f}" if round(best, 2) >= threshold else f"{best:.2f}"   # 0.6396 isn't "0.64 < 0.64"
        detail = f"best averaged p({event.keyword}) {shown} < {threshold:g}, mostly '{winner}'"
        if event.det:
            detail += f"; '{event.det.label}' fired instead"
        return best, detail
    best = float(avg[np.ix_(inside, [labels.index(k) for k in sr.KEYWORDS])].max())
    return best, f"no detection; highest averaged keyword p {best:.2f}"


def make_reel(recordings, loaded, out_dir, threshold, suppress_s, tolerance_s, avg_s, *, stem="public_val_reel",
              minutes=REEL_MINUTES, seed=REEL_SEED, sources=None, events=None, manifest_path=None, info=None,
              close_s=None):
    """Builds the reel files in out_dir from scored recordings (snapshot_eval.py's recordings and
    loaded lists; each WAV's per-window results are <wav stem>.csv next to it). close_s: what the
    recordings were loaded with (score_results.load_recording()), for the info. Returns the info dict."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    dets, candidates = find_events(loaded, threshold, suppress_s, tolerance_s)
    summary = source_summary(recordings, loaded, dets, candidates)
    chosen = plan(recordings, loaded, dets, candidates, minutes, rng, sources, events)
    pieces = read_manifest(manifest_path)
    sample_rate = sf.info(str(recordings[0])).samplerate

    audio, segments, windows, truth, detections = [], [], [], [], []
    fieldnames, cache, word_cache = None, {}, {}
    t, previous = 0.0, None
    for n, e in enumerate(chosen, 1):
        wav, rec = pathlib.Path(recordings[e.rec]), loaded[e.rec]
        src = source_of(wav)
        if n > 1:
            gap = SOURCE_GAP_S if src != previous else GAP_S
            audio.append(np.zeros(round(gap * sample_rate), dtype=np.float32))
            t += gap
        previous = src
        first, last = round(e.start_s * sample_rate), round(e.end_s * sample_rate)
        clip, _ = sf.read(str(wav), start=first, stop=last, dtype="float32", always_2d=True)
        clip = clip[:, 0].copy()
        fade = min(round(FADE_S * sample_rate), len(clip) // 2)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            clip[:fade] *= ramp
            clip[-fade:] *= ramp[::-1]
        audio.append(clip)
        start_s, end_s = first / sample_rate, first / sample_rate + len(clip) / sample_rate
        offset = t - start_s

        if e.rec not in cache:
            cache[e.rec] = load_window_rows(wav.with_suffix(".csv"))
        fieldnames, rows = cache[e.rec]
        for r in rows:
            centre = float(r["start_s"]) + sr.WINDOW_LEN_S / 2
            if start_s <= centre <= end_s:
                windows.append({**r, "window": len(windows), "start_s": f"{float(r['start_s']) + offset:.4f}",
                                "end_s": f"{float(r['end_s']) + offset:.4f}"})
        for s0, s1, label in rec.keyword_spans + rec.ignore_spans:
            if s0 < end_s and start_s < s1:
                truth.append((max(s0, start_s) + offset, min(s1, end_s) + offset, label))
        for d in dets[e.rec]:
            if start_s <= d.time_s <= end_s:
                detections.append((d.time_s + offset, d.label, d.p, d.outcome))

        labels = [c[len("p_"):] for c in fieldnames if c.startswith("p_")]
        p, detail = describe(e, rows, labels, avg_s, threshold, dets[e.rec], suppress_s)
        close = [label for s0, s1, label in rec.close_spans if s0 < end_s and start_s < s1]
        if close:
            detail += f"; {' and '.join(repr(k) for k in close)} just after another keyword: not scored"
        if e.kind == "false_accept":
            heard = spoken_words(pieces, wav.name, e.det.time_s - HEARD_BEFORE_S, e.det.time_s + HEARD_AFTER_S,
                                 word_cache)
            if heard is not None:
                detail += f', heard "{heard}"' if heard else ", no timed words here"
        at = e.span[0] if e.span else (e.det.time_s - sr.WINDOW_LEN_S / 2 if e.det else start_s)
        src_file, src_time_s = source_location(pieces, wav.name, at)
        segments.append({
            "segment": n, "reel_start_s": round(t, 3), "reel_end_s": round(t + end_s - start_s, 3), "source": src,
            "event": e.kind, "keyword": e.keyword, "p": round(p, 4) if p == p else "", "detail": detail,
            "recording": wav.name, "rec_start_s": round(start_s, 3), "rec_end_s": round(end_s, 3),
            "src_file": src_file, "src_time_s": src_time_s})
        t += end_s - start_s

    signal = np.concatenate(audio) if audio else np.zeros(0, dtype=np.float32)
    sf.write(str(out_dir / f"{stem}.wav"), signal, sample_rate, subtype="PCM_16")
    with open(out_dir / f"{stem}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(windows)
    with open(out_dir / f"{stem}_truth.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s", "label"])
        writer.writerows([(f"{a:.4f}", f"{b:.4f}", label) for a, b, label in sorted(truth)])
    with open(out_dir / f"{stem}_detections.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "label", "p", "outcome"])
        writer.writerows([(f"{a:.4f}", label, f"{p:.4f}", outcome) for a, label, p, outcome in sorted(detections)])
    with open(out_dir / f"{stem}_segments.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SEGMENT_FIELDS)
        writer.writeheader()
        writer.writerows(segments)
    with open(out_dir / f"{stem}_segments.txt", "w") as f:
        for s in segments:
            f.write(f"{s['reel_start_s']:.3f}\t{s['reel_end_s']:.3f}\t{segment_title(s)}\n")

    counts = {}
    for s in segments:
        counts.setdefault(s["source"], {}).setdefault(s["event"], 0)
        counts[s["source"]][s["event"]] += 1
    reel_info = {
        **(info or {}), "threshold": threshold, "avg_s": avg_s, "suppress_s": suppress_s, "tolerance_s": tolerance_s,
        "close_keyword_s": close_s,
        "minutes_requested": minutes, "seed": seed, "sources": sources, "events": sorted(events) if events else None,
        "reel_minutes": round(len(signal) / sample_rate / 60, 2), "segments": len(segments),
        "segments_by_source": counts, "at_threshold_by_source": summary,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / f"{stem}_info.json").write_text(json.dumps(reel_info, indent=1) + "\n")
    return reel_info


def segment_title(s):
    """One line for a segment, as the Audacity labels and view_results.py show it."""
    keyword = f" '{s['keyword']}'" if s["keyword"] else ""
    return f"{s['segment']}. {SOURCE_NAMES.get(s['source'], s['source'])}: {EVENT_NAMES[s['event']]}{keyword}, {s['detail']}"


def read_info(wav):
    path = pathlib.Path(wav).with_name(pathlib.Path(wav).stem + "_info.json")
    return json.loads(path.read_text()) if path.exists() else None


def info_title(info):
    """One line for the whole reel."""
    if not info:
        return ""
    at = f"threshold {info['threshold']:g}"
    if info.get("threshold_budget"):
        at += f" (val's {info['threshold_budget']} FA/hour budget)"
    return f"{info.get('model_version', '?')} public {info.get('split', REEL_SPLIT)} reel, {at}"


def history_row(version):
    """The public val history row of a model version (snapshot_eval.py keeps one per version)."""
    import snapshot_eval as se
    path = se.DATASET_DIRS["public"] / REEL_SPLIT / se.HISTORY_FILE_NAME
    rows = [r for r in se.read_history(path, se.history_fields(per_source=True)) if r["model_version"] == version]
    if not rows:
        sys.exit(f"{path} has no {version} row: score it first (snapshot_eval.py -v {version} --dataset public)")
    return rows[-1]


def logged_reel(version):
    """The reel logged with a version's public val snapshot (in its MLflow run's artifacts)."""
    import eval_tracking
    row = history_row(version)
    wav = eval_tracking.MLFLOW_ARTIFACT_DIR / row["mlflow_run_id"] / "artifacts" / "reel" / f"public_{REEL_SPLIT}_reel.wav"
    if not wav.exists():
        sys.exit(f"{version}'s public val snapshot (MLflow run {row['mlflow_run_id']}) has no reel: build one "
                 f"with a reel option, e.g. --minutes {REEL_MINUTES:g}")
    return wav


def build_for_version(version, out_dir=None, minutes=REEL_MINUTES, seed=REEL_SEED, sources=None, events=None,
                      budget=REEL_BUDGET, threshold=None):
    """A reel of a version from the per-window results in eval_recordings_public/val/, which must be
    that version's (results_model.json). Returns the WAV path."""
    import snapshot_eval as se
    row = history_row(version)
    split_dir = se.DATASET_DIRS["public"] / REEL_SPLIT
    stamp_path = split_dir / STAMP_NAME
    stamp = json.loads(stamp_path.read_text()) if stamp_path.exists() else {}
    if stamp.get("model_sha256", "")[:12] != row["model_sha256"] or float(stamp.get("stride_s", -1)) != float(row["stride_s"]):
        sys.exit(f"{split_dir} holds per-window results of {stamp.get('model_version', 'an unknown model')}, not "
                 f"{version}: re-run snapshot_eval.py -v {version} -m {row['model_path']} --dataset public first")
    if threshold is None:
        threshold = row.get(f"threshold_at_{budget}fa", "")
        if threshold == "":
            sys.exit(f"{version}'s row has no threshold for the {budget} FA/hour budget: pass --threshold")
        threshold, threshold_budget = float(threshold), budget
    else:
        threshold_budget = None
    recordings, _ = se.find_recordings(split_dir, se.read_ignore_patterns(split_dir))
    avg_s = float(row["avg_s"])
    close_s = float(row["close_keyword_s"]) if row["close_keyword_s"] else 0.0   # empty: scored before it existed
    print(f"Loading {len(recordings)} recordings' results from {split_dir}...")
    loaded = [sr.load_recording(w.with_suffix(".csv"), se.update_truth(w), avg_s, close_s) for w in recordings]
    out_dir = pathlib.Path(out_dir) if out_dir else split_dir / "reels" / version
    info = make_reel(recordings, loaded, out_dir, threshold, float(row["suppress_s"]), float(row["tolerance_s"]), avg_s,
                     stem=f"public_{REEL_SPLIT}_reel", minutes=minutes, seed=seed, sources=sources, events=events,
                     manifest_path=split_dir / "manifest.csv", close_s=close_s,
                     info={"model_version": version, "model_path": row["model_path"], "model_sha256": row["model_sha256"],
                           "split": REEL_SPLIT, "threshold_budget": threshold_budget})
    print_summary(info)
    return out_dir / f"public_{REEL_SPLIT}_reel.wav"


def print_summary(info):
    print(f"{info_title(info)}: {info['segments']} segments, {info['reel_minutes']:.1f} min")
    for src, s in info["at_threshold_by_source"].items():
        recall = f"recall {100 * s['recall']:3.0f}% of {s['keyword_spans']:3d}" if s["recall"] is not None else " " * 17
        got = ", ".join(f"{n} {kind.replace('_', ' ')}" for kind, n in info["segments_by_source"].get(src, {}).items())
        print(f"  {src:6s} {recall}  {s['fa_per_hour']:6.1f} FA/hour   reel: {got or '-'}")


def add_reel_args(parser):
    """The options that build a reel (public_reel.py, view_results.py --public)."""
    parser.add_argument("--minutes", type=float, help=f"reel length, about (default: {REEL_MINUTES:g})")
    parser.add_argument("--seed", type=int, help=f"which random picks (default: {REEL_SEED})")
    parser.add_argument("--sources", help="comma-separated, e.g. ami,swc (default: all)")
    parser.add_argument("--events", help=f"comma-separated of {','.join(EVENTS)} (default: all)")
    parser.add_argument("--budget", type=int, help=f"use val's threshold for this FA/hour budget (default: {REEL_BUDGET})")
    parser.add_argument("--threshold", type=float, help="score at this threshold instead")


def reel_options(args):
    """build_for_version() keyword arguments from add_reel_args() options, or None if none was given."""
    given = {k: getattr(args, k) for k in ("minutes", "seed", "sources", "events", "budget", "threshold")
             if getattr(args, k) is not None}
    if not given:
        return None
    for k in ("sources", "events"):
        if k in given:
            given[k] = [x.strip() for x in given[k].split(",") if x.strip()]
    bad = [e for e in given.get("events", []) if e not in EVENTS]
    if bad:
        sys.exit(f"unknown --events {bad} (one of {', '.join(EVENTS)})")
    bad = [s for s in given.get("sources", []) if s not in SOURCE_NAMES]
    if bad:
        sys.exit(f"unknown --sources {bad} (one of {', '.join(SOURCE_NAMES)})")
    return given


def main():
    parser = argparse.ArgumentParser(description="Build a listening reel of one model on the public val set.")
    parser.add_argument("-v", "--version", required=True, help="model version, e.g. v11 (its public val history row)")
    parser.add_argument("-o", "--out-dir", help="default: eval_recordings_public/val/reels/<version>/")
    add_reel_args(parser)
    args = parser.parse_args()
    wav = build_for_version(args.version, out_dir=args.out_dir, **(reel_options(args) or {}))
    print(f"Wrote {wav} (+ results, truth, detections, segments). Play it: "
          f"python EvalScripts/view_results.py -w {wav}")


if __name__ == "__main__":
    main()
