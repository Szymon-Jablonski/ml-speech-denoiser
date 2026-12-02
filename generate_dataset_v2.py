#!/usr/bin/env python3
"""Generate DenoiserDataV2: supervised (noisy, clean) speech pairs at 44.1 kHz.

Speech: Common Voice 27 PL (validated.tsv). Noise: UrbanSound8K (70%) and
synthetic white / pink / brown noise (30%, equal thirds). SNR: 10, 5, 0 dB.

Splits: train, val, and a small test set (default 100) of completely new,
unrelated data: its speakers, sentences, UrbanSound8K recordings and noise
seeds appear in neither train nor val.

Train / validation separation
  * Speakers: about 10% of speakers are held out. Half of the validation clips
    come from them (val_unseen), half from training speakers (val_seen), never
    the same clip as in training.
  * Speakers are sampled round-robin (one clip per speaker per round, at most
    MAX_CLIPS_PER_SPEAKER), so the data covers as many voices as possible.
  * Sentences: no sentence text appears in both train and validation.
  * UrbanSound8K: train uses folds 1-8 and validation folds 9-10. Each original
    recording (fsID) is assigned to its lowest fold, so excerpts of one
    recording never end up in both splits. The test set takes whole recordings
    out of the validation folds, class-balanced.
  * Synthetic noise: every sample gets its own random seed.

Every output file is 44,100 Hz mono PCM-16 and exactly as long as its speech
recording. Noise is looped when shorter and cut (random offset) when longer.

Usage (from the repository root):
    .venv/bin/python generate_dataset_v2.py
    .venv/bin/python generate_dataset_v2.py --train 50 --val 20 --test 10 --out /tmp/test
"""

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

SAMPLE_RATE = 44100
SNR_LEVELS = [10, 5, 0]
URBAN_SHARE = 0.70
COLORED_TYPES = ["white", "pink", "brown"]
TRAIN_FOLDS = list(range(1, 9))
VAL_FOLDS = [9, 10]
HELDOUT_SPEAKER_FRACTION = 0.10
VAL_UNSEEN_SHARE = 0.50
MAX_CLIPS_PER_SPEAKER = 10
MIN_SPEECH_SEC, MAX_SPEECH_SEC = 1.0, 15.0
MIN_URBAN_SEC = 1.0          # very short excerpts would be looped many times
PEAK_LEVEL = 0.99
FOLDERS = {"train": "Train", "val": "Validation", "test": "Test"}
# Columns written to the metadata CSVs (other fields are only used internally).
CSV_COLUMNS = ["id", "noisy_path", "clean_path", "speech_path",
               "noise_path", "noise_type", "noise_class", "snr_db", "duration_sec"]
SPLITS = list(FOLDERS)


# ----------------------------------------------------------------- utilities
def require(cond, msg):
    if not cond:
        raise SystemExit(f"ERROR: {msg}")


def read_table(path, tsv):
    with open(path, encoding="utf-8", newline="") as f:
        # Common Voice sentences contain literal quotes: no CSV quoting for TSV.
        return list(csv.DictReader(f, delimiter="\t" if tsv else ",",
                                   quoting=csv.QUOTE_NONE if tsv else csv.QUOTE_MINIMAL))


def write_table(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def round_robin(clips_by_speaker, n, rng, cap):
    """Take up to n clips, one per speaker per round, at most `cap` per speaker."""
    queues = {s: list(c) for s, c in clips_by_speaker.items()}
    for q in queues.values():
        rng.shuffle(q)
    chosen = []
    for _ in range(cap):
        speakers = [s for s, q in queues.items() if q]
        rng.shuffle(speakers)
        for s in speakers:
            if len(chosen) == n:
                return chosen
            chosen.append(queues[s].pop())
        if not speakers:
            break
    return chosen


def balanced(values, n, rng):
    out = [values[i % len(values)] for i in range(n)]
    rng.shuffle(out)
    return out


# ------------------------------------------------------------------- planning
def load_speech(cv_root):
    durations = {r["clip"]: int(r["duration[ms]"]) / 1000
                 for r in read_table(cv_root / "clip_durations.tsv", tsv=True)}
    clips, seen = [], set()
    for r in read_table(cv_root / "validated.tsv", tsv=True):
        d = durations.get(r["path"])
        if (r["path"] in seen or d is None or not r["client_id"]
                or not MIN_SPEECH_SEC <= d <= MAX_SPEECH_SEC):
            continue
        seen.add(r["path"])
        clips.append({"client_id": r["client_id"], "clip": r["path"],
                      "sentence": r["sentence"], "gender": r.get("gender", ""),
                      "age": r.get("age", ""), "cv_duration_sec": d})
    return clips


def plan_speech(clips, n_train, n_val, n_test, rng):
    by_spk = defaultdict(list)
    for c in clips:
        by_spk[c["client_id"]].append(c)
    speakers = sorted(by_spk)
    rng.shuffle(speakers)
    # Test speakers: twice as many as test clips (one clip each, rest are spares).
    test_spk, speakers = speakers[:2 * n_test], speakers[2 * n_test:]
    n_held = max(1, round(len(speakers) * HELDOUT_SPEAKER_FRACTION))
    held, rest = speakers[:n_held], speakers[n_held:]

    # 0. Test clips: one per test speaker. Their sentences are excluded everywhere.
    test = round_robin({s: by_spk[s] for s in test_spk}, n_test, rng, 1)
    require(len(test) == n_test, "not enough speech for the test set")
    test_sentences = {c["sentence"] for c in test}

    n_unseen = round(n_val * VAL_UNSEEN_SHARE)
    n_seen = n_val - n_unseen
    # 1. Unseen-speaker validation clips from the held-out speakers.
    val_unseen = round_robin({s: [c for c in by_spk[s] if c["sentence"] not in test_sentences]
                              for s in held}, n_unseen, rng, MAX_CLIPS_PER_SPEAKER)
    require(len(val_unseen) == n_unseen, "not enough held-out speech for validation")
    unseen_sentences = {c["sentence"] for c in val_unseen}

    # 2. Training clips: all other speakers, round-robin.
    train_pool = {s: [c for c in by_spk[s] if c["sentence"] not in unseen_sentences
                      and c["sentence"] not in test_sentences] for s in rest}
    train = round_robin(train_pool, n_train, rng, MAX_CLIPS_PER_SPEAKER)
    require(len(train) == n_train, "not enough speech clips for training")
    train_sentences = {c["sentence"] for c in train}
    train_clips = {c["clip"] for c in train}

    # 3. Seen-speaker validation clips: other clips of the training speakers,
    #    with sentences that are not in training.
    train_spk = sorted({c["client_id"] for c in train})
    seen_pool = {s: [c for c in by_spk[s] if c["clip"] not in train_clips
                     and c["sentence"] not in train_sentences
                     and c["sentence"] not in test_sentences] for s in train_spk}
    val_seen = round_robin(seen_pool, n_seen, rng, 2)
    require(len(val_seen) == n_seen, "not enough seen-speaker speech for validation")

    for c in train:
        c["speaker_group"] = "train"
    for c in val_seen:
        c["speaker_group"] = "val_seen"
    for c in val_unseen:
        c["speaker_group"] = "val_unseen"
    for c in test:
        c["speaker_group"] = "test"
    # Spare clips replace any that fail to decode.
    chosen = train_clips | {c["clip"] for c in val_seen + val_unseen + test}
    val_sentences = unseen_sentences | {c["sentence"] for c in val_seen}
    used_spk = {c["client_id"] for c in test}
    spares = {
        "train": [c for s in rest for c in train_pool[s]
                  if c["clip"] not in chosen and c["sentence"] not in val_sentences],
        "val_seen": [c for s in train_spk for c in seen_pool[s] if c["clip"] not in chosen],
        "val_unseen": [c for s in held for c in by_spk[s] if c["clip"] not in chosen
                       and c["sentence"] not in train_sentences | test_sentences],
        # A spare test clip must come from a test speaker not used yet.
        "test": [by_spk[s][0] for s in test_spk if s not in used_spk
                 and by_spk[s][0]["sentence"] not in train_sentences | val_sentences],
    }
    for v in spares.values():
        rng.shuffle(v)
    return {"train": train, "val": val_seen + val_unseen, "test": test}, spares, len(held)


def load_urban(us_root):
    rows = read_table(us_root / "metadata" / "UrbanSound8K.csv", tsv=False)
    lowest = {}
    for r in rows:
        lowest[r["fsID"]] = min(lowest.get(r["fsID"], 99), int(r["fold"]))
    pools = {"train": [], "val": []}
    for r in rows:
        if float(r["end"]) - float(r["start"]) < MIN_URBAN_SEC:
            continue
        split = "train" if lowest[r["fsID"]] in TRAIN_FOLDS else "val"
        if int(r["fold"]) not in (TRAIN_FOLDS if split == "train" else VAL_FOLDS):
            continue  # stray excerpt of a recording that spans train and val folds
        pools[split].append({
            "noise_path": str(us_root / "audio" / f"fold{r['fold']}" / r["slice_file_name"]),
            "noise_source_id": r["fsID"], "noise_fold": int(r["fold"]),
            "noise_class_id": int(r["classID"]), "noise_class": r["class"],
            "noise_salience": int(r["salience"]),
        })
    return pools


def reserve_test_noise(val_pool, n_urban_test, rng):
    """Move whole source recordings, class-balanced, from the val pool to test."""
    need = math.ceil(n_urban_test / 10)
    by_class = defaultdict(lambda: defaultdict(list))
    for r in val_pool:
        by_class[r["noise_class_id"]][r["noise_source_id"]].append(r)
    test_ids = set()
    for c in sorted(by_class):
        ids = sorted(by_class[c])
        rng.shuffle(ids)
        got = 0
        for i in ids:
            if got >= need or len(ids) - len(test_ids & set(ids)) <= 1:
                break
            test_ids.add(i)
            got += len(by_class[c][i])
    return ([r for r in val_pool if r["noise_source_id"] not in test_ids],
            [r for r in val_pool if r["noise_source_id"] in test_ids])


def pick_urban(pool, classes, rng):
    """Class-balanced picks; within a class, no reuse until all excerpts used."""
    by_class = defaultdict(list)
    for r in pool:
        by_class[r["noise_class_id"]].append(r)
    queues = {c: [] for c in by_class}
    out = []
    for c in classes:
        if not queues[c]:
            queues[c] = list(by_class[c])
            rng.shuffle(queues[c])
        out.append(queues[c].pop())
    return out


def plan_split(split, speech, urban_pool, seed):
    rng = random.Random(seed)
    n = len(speech)
    n_urban = round(n * URBAN_SHARE)
    kinds = ["urban"] * n_urban + balanced(COLORED_TYPES, n - n_urban, rng)
    rng.shuffle(kinds)
    snrs = {k: balanced(SNR_LEVELS, kinds.count(k), rng) for k in set(kinds)}
    urban = iter(pick_urban(urban_pool, balanced(list(range(10)), n_urban, rng), rng))
    empty_noise = {"noise_path": "", "noise_source_id": "", "noise_fold": "",
                   "noise_class_id": "", "noise_class": "", "noise_salience": ""}
    rows = []
    for i, (sp, kind) in enumerate(zip(speech, kinds)):
        name = f"{split}_{i:05d}"
        rows.append({
            "id": name, "split": split, "speaker_group": sp["speaker_group"],
            "client_id": sp["client_id"], "gender": sp["gender"], "age": sp["age"],
            "sentence": sp["sentence"], "speech_path": sp["speech_path"],
            "noise_type": kind,
            **(next(urban) if kind == "urban" else empty_noise),
            "snr_db": snrs[kind].pop(),
            "seed": seed * 100_000 + i,
            "noisy_path": f"{FOLDERS[split]}/{name}_noisy.wav",
            "clean_path": f"{FOLDERS[split]}/{name}_clean.wav",
        })
    return rows


# ---------------------------------------------------------------- generation
def load_mono_44k(path):
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:  # upsample or downsample to exactly 44.1 kHz
        r = Fraction(SAMPLE_RATE, sr)
        x = resample_poly(x, r.numerator, r.denominator)
    return x


def colored_noise(kind, n, rng):
    white = rng.standard_normal(n)
    if kind == "white":
        return white
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    f[0] = f[1]                                  # avoid division by zero at DC
    spec *= 1 / np.sqrt(f) if kind == "pink" else 1 / f   # 1/f or 1/f^2 power
    spec[0] = 0
    return np.fft.irfft(spec, n)


def fit_length(noise, n, rng):
    """Loop noise if shorter than the speech, cut it (random offset) if longer."""
    loops = math.ceil(n / len(noise))
    if loops > 1:
        noise = np.tile(noise, loops + 1)        # +1: room for a random offset
    start = int(rng.integers(0, len(noise) - n + 1))
    return noise[start:start + n], loops


def make_pair(row, out_dir):
    try:
        rng = np.random.default_rng(row["seed"])
        speech = load_mono_44k(row["speech_path"])
        n = len(speech)
        s_rms = np.sqrt(np.mean(speech ** 2))
        if n == 0 or s_rms < 1e-6:
            return row, "silent or empty speech"
        if row["noise_type"] == "urban":
            noise, loops = fit_length(load_mono_44k(row["noise_path"]), n, rng)
        else:
            noise, loops = colored_noise(row["noise_type"], n, rng), 1
        n_rms = np.sqrt(np.mean(noise ** 2))
        if n_rms < 1e-6:
            return row, "silent noise"
        noise *= s_rms / (n_rms * 10 ** (row["snr_db"] / 20))
        noisy = speech + noise
        scale = PEAK_LEVEL / max(np.abs(noisy).max(), np.abs(speech).max())
        sf.write(out_dir / row["noisy_path"], noisy * scale, SAMPLE_RATE, subtype="PCM_16")
        sf.write(out_dir / row["clean_path"], speech * scale, SAMPLE_RATE, subtype="PCM_16")

        # Re-read the saved files and verify them.
        clean, sr1 = sf.read(out_dir / row["clean_path"], dtype="float64")
        nsy, sr2 = sf.read(out_dir / row["noisy_path"], dtype="float64")
        if not (sr1 == sr2 == SAMPLE_RATE and clean.shape == nsy.shape == (n,)):
            return row, "saved files have wrong rate or length"
        measured = 10 * np.log10(np.mean(clean ** 2) / np.mean((nsy - clean) ** 2))
        if abs(measured - row["snr_db"]) > 0.2:
            return row, f"measured SNR {measured:.2f} dB"
        return {**row, "measured_snr_db": round(float(measured), 3),
                "noise_loops": loops, "num_samples": n,
                "duration_sec": round(n / SAMPLE_RATE, 4),
                "sample_rate": SAMPLE_RATE}, None
    except Exception as e:  # decoding errors etc.
        return row, f"{type(e).__name__}: {e}"


def _worker(args):
    return make_pair(*args)


def generate(rows, spares, out_dir, workers):
    done, todo = [], rows
    while todo:
        failed = []
        desc = f"Generating {todo[0]['split']}"
        with Pool(workers) as pool:
            for result, err in tqdm(pool.imap_unordered(_worker, [(r, out_dir) for r in todo]),
                                    total=len(todo), desc=desc):
                if err:
                    failed.append((result, err))
                else:
                    done.append(result)
        todo = []
        for row, err in failed:  # swap in a spare clip from the same speaker group
            sp = spares[row["speaker_group"]]
            require(sp, f"no spare clips left for {row['speaker_group']}")
            new = sp.pop()
            print(f"  {row['id']}: {err} -> replaced {Path(row['speech_path']).name} "
                  f"with {new['clip']}", file=sys.stderr)
            todo.append({**row, "client_id": new["client_id"], "gender": new["gender"],
                         "age": new["age"], "sentence": new["sentence"],
                         "speech_path": new["speech_path"]})
    return sorted(done, key=lambda r: r["id"])


# ----------------------------------------------------------------- reporting
DISJOINT_KEYS = ("speech_path", "sentence", "noise_path", "noise_source_id", "seed")


def shared(key, rows_a, rows_b):
    a = {r[key] for r in rows_a if r[key] != ""}
    return len(a & {r[key] for r in rows_b if r[key] != ""})


def overlap_report(splits):
    train, val, test = splits["train"], splits["val"], splits["test"]
    tr_spk = {r["client_id"] for r in train}
    report = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        pair = {f"shared_{k}": shared(k, splits[a], splits[b])
                for k in DISJOINT_KEYS + ("client_id",)}
        for k in DISJOINT_KEYS:
            require(pair[f"shared_{k}"] == 0, f"{a}/{b} overlap: {k} = {pair[f'shared_{k}']}")
        if "test" in (a, b):
            require(pair["shared_client_id"] == 0, f"{a}/{b} share speakers")
        report[f"{a}_vs_{b}"] = pair
    require(shared("noise_fold", train, val + test) == 0, "train shares UrbanSound folds")
    report.update({
        "speakers_train": len(tr_spk),
        "speakers_val": len({r["client_id"] for r in val}),
        "speakers_test": len({r["client_id"] for r in test}),
        "val_rows_from_unseen_speakers": sum(r["client_id"] not in tr_spk for r in val),
        "val_rows_from_seen_speakers": sum(r["client_id"] in tr_spk for r in val),
        "max_clips_per_speaker_train": max(Counter(r["client_id"] for r in train).values()),
        "max_clips_per_speaker_val": max(Counter(r["client_id"] for r in val).values()),
        "max_clips_per_speaker_test": max(Counter(r["client_id"] for r in test).values()),
    })
    require(all(r["speaker_group"] != "val_unseen" or r["client_id"] not in tr_spk for r in val),
            "a held-out speaker appears in training")
    return report


def summary(rows):
    return {"pairs": len(rows),
            "hours": round(sum(r["duration_sec"] for r in rows) / 3600, 2),
            "noise_type": dict(Counter(r["noise_type"] for r in rows)),
            "snr_db": dict(Counter(r["snr_db"] for r in rows)),
            "speaker_group": dict(Counter(r["speaker_group"] for r in rows)),
            "urban_class": dict(Counter(r["noise_class"] for r in rows if r["noise_class"])),
            "looped_noise": sum(r["noise_loops"] > 1 for r in rows)}


# ---------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cv-root", type=Path, default=Path("CommonVoice27_PL/pl"))
    p.add_argument("--urban-root", type=Path, default=Path("UrbanSound8K"))
    p.add_argument("--out", type=Path, default=Path("DenoiserDataV2"))
    p.add_argument("--train", type=int, default=7000)
    p.add_argument("--val", type=int, default=1750)
    p.add_argument("--test", type=int, default=100, help="small test set, 1-100")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()

    require(1 <= a.test <= 100, "--test must be between 1 and 100")
    require(not a.out.exists() or not any(a.out.iterdir()),
            f"{a.out} is not empty; use a fresh directory")
    rng = random.Random(a.seed)

    clips = load_speech(a.cv_root)
    speech, spares, n_held = plan_speech(clips, a.train, a.val, a.test, rng)
    for group in list(speech.values()) + list(spares.values()):
        for c in group:
            c["speech_path"] = str(a.cv_root / "clips" / c["clip"])
    urban = load_urban(a.urban_root)
    urban["val"], urban["test"] = reserve_test_noise(
        urban["val"], round(a.test * URBAN_SHARE), rng)
    plans = {s: plan_split(s, speech[s], urban[s], a.seed + 1 + i)
             for i, s in enumerate(SPLITS)}
    overlap_report(plans)
    for rows in plans.values():
        for r in rows:
            require(Path(r["speech_path"]).is_file(), f"missing {r['speech_path']}")
            require(not r["noise_path"] or Path(r["noise_path"]).is_file(),
                    f"missing {r['noise_path']}")
    print(f"Planned: {a.train} train / {a.val} val / {a.test} test pairs; "
          f"{n_held} held-out speakers. Overlap checks passed.")

    for folder in FOLDERS.values():
        (a.out / folder).mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(a).items()}
    config.update({k: str(v) for k, v in config.items() if isinstance(v, Path)})
    config.update({"sample_rate": SAMPLE_RATE, "snr_levels": SNR_LEVELS,
                   "urban_share": URBAN_SHARE, "colored_types": COLORED_TYPES,
                   "train_folds": TRAIN_FOLDS, "val_folds": VAL_FOLDS,
                   "test_noise": "whole recordings reserved from the val folds",
                   "heldout_speaker_fraction": HELDOUT_SPEAKER_FRACTION,
                   "val_unseen_share": VAL_UNSEEN_SHARE,
                   "max_clips_per_speaker": MAX_CLIPS_PER_SPEAKER,
                   "speech_duration_sec": [MIN_SPEECH_SEC, MAX_SPEECH_SEC],
                   "min_urban_excerpt_sec": MIN_URBAN_SEC, "peak_level": PEAK_LEVEL,
                   "paths": "noisy/clean relative to dataset root; sources relative to repo"})
    (a.out / "config.json").write_text(json.dumps(config, indent=2))

    result = {}
    for split in SPLITS:
        result[split] = generate(plans[split], spares, a.out, a.workers)
        require(len(result[split]) == len(plans[split]), f"{split}: wrong pair count")
        write_table(a.out / f"{split}_metadata.csv",
                    [{k: r[k] for k in CSV_COLUMNS} for r in result[split]])

    report = {"overlap": overlap_report(result),
              **{s: summary(result[s]) for s in SPLITS}}
    (a.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (a.out / "COMPLETE.json").write_text(json.dumps({"checks_passed": True}))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Done: {a.out}")


if __name__ == "__main__":
    main()
