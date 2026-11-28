"""Embed every local xeno-canto recording with Perch 2.0 into one EmbeddingStore.

Usage:
    .venv/bin/python scripts/embed_dataset.py              # all 2,500 recordings
    .venv/bin/python scripts/embed_dataset.py --limit 20   # quick run on the first 20 ids
    .venv/bin/python scripts/embed_dataset.py --hop 2.5    # denser windows -> perch_v2_hop2.5.*

Resumable: each recording is first written to datasets/embeddings/<name>_parts/XC<id>.npz
(skipped if present), then all parts are merged into <name>.npz, <name>.json (manifest),
<name>_logits.npy and <name>_classes.txt. If nothing is new, the merge is skipped too.
Recordings are decoded in a thread pool while the GPU embeds; windows of several
recordings share fixed-size model batches. Works only on the local dataset: downloads nothing.
"""

import argparse
import collections
import datetime
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from birdid import config
from birdid.data import audio as audio_lib
from birdid.data import metadata as metadata_lib
from birdid.embedding.store import EmbeddingStore, StorePaths

PART_KEYS = ("vectors", "logits", "start_s", "raw_norm", "peak", "n_windows")
GROUP_WINDOWS = 4 * config.EMBED_BATCH  # pool this many windows of several recordings per model call


def ids_digest(ids) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def decode_ahead(md, ids, workers, prefetch=32):
    """Yield (id, audio or exception) in order, decoding at most `prefetch` recordings ahead."""
    def decode(xc_id):
        try:
            return xc_id, audio_lib.load_audio(metadata_lib.audio_path(md, xc_id))
        except Exception as e:  # noqa: BLE001 - report any decode failure per recording
            return xc_id, e

    with ThreadPoolExecutor(workers) as pool:
        pending = collections.deque()
        it = iter(ids)
        for xc_id in it:
            pending.append(pool.submit(decode, xc_id))
            if len(pending) >= prefetch:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def write_part(path, emb):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, vectors=emb.vectors, logits=emb.logits, start_s=emb.start_s, raw_norm=emb.raw_norm,
             peak=emb.peak, n_windows=emb.n_windows)
    os.replace(tmp, path)


def embed_missing(md, todo, paths, args, report):
    """Decode and embed recordings without a part file. Loads the model only if needed."""
    embedder = None
    group = []  # (id, audio)

    def flush():
        nonlocal embedder
        if not group:
            return
        if embedder is None:
            from birdid.embedding.model import PerchEmbedder  # imports TensorFlow
            t = time.perf_counter()
            embedder = PerchEmbedder(require_gpu=not args.allow_cpu, hop_s=args.hop)
            report["model_load_s"] = round(time.perf_counter() - t, 1)
            report["model"] = embedder.info()
            paths.classes.write_text("\n".join(embedder.class_names) + "\n")
        t = time.perf_counter()
        results = embedder.embed_many([a for _, a in group])
        report["embed_s"] += time.perf_counter() - t
        if "first_group_s" not in report:
            report["first_group_s"] = round(time.perf_counter() - t, 1)  # includes the one XLA compilation
        for (xc_id, _), emb in zip(group, results):
            write_part(paths.parts / f"XC{xc_id}.npz", emb)
        report["embedded"] += len(group)
        group.clear()

    t_start = time.perf_counter()
    for i, (xc_id, result) in enumerate(decode_ahead(md, todo, args.workers), 1):
        if isinstance(result, Exception):
            report["failed"][str(xc_id)] = f"{type(result).__name__}: {result}"
            print(f"  XC{xc_id}: decode failed: {result}", file=sys.stderr)
            continue
        group.append((xc_id, result))
        n_group_windows = sum(max(1, 1 + int((len(a) / config.SAMPLE_RATE - config.WINDOW_S) // args.hop))
                              for _, a in group)
        if n_group_windows >= GROUP_WINDOWS:
            flush()
        if i % 100 == 0 or i == len(todo):
            elapsed = time.perf_counter() - t_start
            print(f"  {i}/{len(todo)} decoded, {report['embedded']} embedded, {elapsed:.0f} s", flush=True)
    flush()
    return embedder


def merge(md, ids, paths, args, report):
    """Concatenate the parts of `ids` into the store files and write the manifest."""
    parts = []
    for xc_id in ids:
        part_path = paths.parts / f"XC{xc_id}.npz"
        if part_path.exists():
            parts.append((xc_id, part_path))
    counts = []
    for xc_id, p in parts:
        with np.load(p) as f:
            counts.append((len(f["vectors"]), int(f["n_windows"])))
    n_total = sum(c for c, _ in counts)
    with_windows = [(xc_id, p) for (xc_id, p), (c, _) in zip(parts, counts) if c > 0]
    no_windows = [int(xc_id) for (xc_id, _), (c, _) in zip(parts, counts) if c == 0]

    vectors = np.empty((n_total, config.EMBEDDING_DIM), np.float32)
    window_rec = np.empty(n_total, np.int32)
    start_s = np.empty(n_total, np.float32)
    raw_norm = np.empty(n_total, np.float32)
    logits = np.lib.format.open_memmap(paths.logits.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32,
                                       shape=(n_total, config.NUM_CLASSES))
    row, min_kept_peak = 0, np.inf
    for rec_row, (xc_id, p) in enumerate(with_windows):
        with np.load(p) as f:
            n = len(f["vectors"])
            vectors[row:row + n] = f["vectors"]
            logits[row:row + n] = f["logits"]
            start_s[row:row + n] = f["start_s"]
            raw_norm[row:row + n] = f["raw_norm"]
            peak = f["peak"]
            min_kept_peak = min(min_kept_peak, float(peak[peak > config.SILENCE_PEAK].min()))
        window_rec[row:row + n] = rec_row
        row += n
    logits.flush()
    del logits
    os.replace(paths.logits.with_suffix(".tmp.npy"), paths.logits)

    all_ids = list(md.index)
    model_info = report.get("model")
    if not model_info and paths.manifest.exists():  # nothing embedded in this run: keep the earlier info
        model_info = json.loads(paths.manifest.read_text()).get("model", {})
    manifest = {
        "model_name": config.MODEL_NAME,
        "embedding_dim": config.EMBEDDING_DIM,
        "num_classes": config.NUM_CLASSES,
        "sample_rate": config.SAMPLE_RATE,
        "window_s": config.WINDOW_S,
        "hop_s": args.hop,
        "silence_peak": config.SILENCE_PEAK,
        "model": model_info,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": str(config.XC_DIR.relative_to(config.REPO_ROOT)),
        "n_recordings": len(with_windows),
        "n_windows": n_total,
        "n_silent_windows": sum(total - kept for kept, total in counts),
        "min_kept_peak": min_kept_peak if np.isfinite(min_kept_peak) else None,
        "recordings_without_windows": no_windows,
        "failed": report["failed"],
        "complete": len(parts) == len(all_ids),
        "ids_digest": ids_digest(ids),
        "files": {"vectors": paths.vectors.name, "logits": paths.logits.name, "classes": paths.classes.name},
    }
    store = EmbeddingStore(vectors=vectors, window_rec=window_rec, window_start_s=start_s, raw_norm=raw_norm,
                           rec_ids=np.array([xc_id for xc_id, _ in with_windows], dtype=np.int64),
                           manifest=manifest)
    store.save(paths)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, help="only the first N recordings (by id), for a quick run")
    p.add_argument("--hop", type=float, default=config.HOP_S, help="window hop in seconds (default: %(default)s)")
    p.add_argument("--workers", type=int, default=4, help="decoding threads (default: %(default)s)")
    p.add_argument("--allow-cpu", action="store_true", help="run without a GPU (slow)")
    args = p.parse_args()

    t0 = time.perf_counter()
    md = metadata_lib.load_metadata()
    ids = list(md.index)[:args.limit] if args.limit else list(md.index)
    paths = StorePaths.for_name(config.embeddings_name(args.hop))
    paths.parts.mkdir(parents=True, exist_ok=True)

    todo = [i for i in ids if not (paths.parts / f"XC{i}.npz").exists()]
    print(f"{len(ids)} recordings selected, {len(ids) - len(todo)} already embedded, {len(todo)} to do"
          f" -> {paths.vectors.parent}/{paths.vectors.stem}.*")
    report = {"embedded": 0, "embed_s": 0.0, "failed": {}}
    embed_missing(md, todo, paths, args, report)

    if report["embedded"] == 0 and paths.manifest.exists() and paths.vectors.exists() and paths.logits.exists():
        old = json.loads(paths.manifest.read_text())
        if old.get("ids_digest") == ids_digest(ids) and old.get("failed", {}).keys() == report["failed"].keys():
            print(f"Up to date ({old['n_recordings']} recordings, {old['n_windows']} windows); nothing merged."
                  f" {time.perf_counter() - t0:.1f} s")
            return

    print("Merging parts ...", flush=True)
    m = merge(md, ids, paths, args, report)
    print(f"\nRecordings: {m['n_recordings']} with windows (of {len(ids)} selected), complete={m['complete']}")
    print(f"Windows:    {m['n_windows']}, silent dropped: {m['n_silent_windows']},"
          f" min kept peak {m['min_kept_peak']:.2g}")
    print(f"No windows: {m['recordings_without_windows'] or 'none'}")
    print(f"Failed:     {m['failed'] or 'none'}")
    if report["embedded"]:
        print(f"Embedded {report['embedded']} recordings; model load {report['model_load_s']} s,"
              f" first group {report['first_group_s']} s (incl. compilation), GPU total {report['embed_s']:.0f} s")
    print(f"Total {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
