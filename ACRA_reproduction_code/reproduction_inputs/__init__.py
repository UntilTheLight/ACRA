"""Rebuild the public-dataset inputs and expose their verification references."""

import hashlib
import io
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._references import ARRAY_REFERENCE, CV100_MANIFEST, THIELEN_LABELS, THIELEN_MANIFEST
from ._stimuli import RMS_UINT32, STIMULUS_BITS


DATASETS = ("thielen", "cv100")
MANIFESTS = {"thielen": THIELEN_MANIFEST, "cv100": CV100_MANIFEST}
# Sample count, sampling rate, and number of stimulus periods per trial.
DESIGN_PARAMETERS = {"thielen": (2150, 512, 2), "cv100": (1100, 500, 1)}


def manifest_bytes(dataset):
    """Return the exact shipped processed-manifest text as UTF-8 bytes."""
    return MANIFESTS[dataset].encode("utf-8")


def array_reference_bytes():
    """Return the canonical reference for dtype, shape, and array hashes."""
    return ARRAY_REFERENCE.encode("utf-8")


def label_arrays(dataset):
    """Rebuild the official trial labels, block indices and stable trial IDs."""
    manifest = json.loads(manifest_bytes(dataset))
    arrays = {}
    for participant in manifest["subjects"]:
        subject = participant["subject"]
        if dataset == "thielen":
            class_count = 20
            labels = np.asarray([ord(value) - ord("A") for value in THIELEN_LABELS[subject - 1]], dtype="<i8")
            trial_ids = np.asarray([
                f"s{subject:02d}_b{index // class_count + 1}_t{index % class_count:02d}"
                for index in range(len(labels))
            ], dtype="<U10")
        else:
            class_count = 4
            labels = np.asarray(participant["official_labels"], dtype="<i8") - 1
            trial_ids = subject * 1000 + np.arange(len(labels), dtype="<i8")
        arrays[f"s{subject}_y"] = labels
        arrays[f"s{subject}_block"] = np.arange(len(labels), dtype="<i8") // class_count + 1
        arrays[f"s{subject}_trial_ids"] = trial_ids
    return arrays


def _event_delay_design(dataset):
    samples, sampling_rate, periods = DESIGN_PARAMETERS[dataset]
    stimulus = STIMULUS_BITS[dataset]
    delays = np.arange(0, 0.401, 0.02)
    times = np.arange(samples, dtype=np.float64)[:, None] / sampling_rate
    design = np.empty((len(stimulus), samples, 2 * len(delays)), dtype="<f4")
    for class_index, code in enumerate(stimulus):
        bits = np.fromiter(code, dtype=np.int8)
        sequence = np.tile(bits, periods)
        changes = np.diff(sequence, prepend=0)
        events = np.arange(len(sequence), dtype=np.float64) / 60.0
        for event_type, sign in enumerate((1, -1)):
            relative_times = times - events[changes == sign]
            causal = relative_times >= 0
            for delay_index, delay in enumerate(delays):
                basis = np.exp(-0.5 * ((relative_times - delay) / 0.012) ** 2)
                design[class_index, :, event_type * len(delays) + delay_index] = (basis * causal).sum(axis=1)
    rms = np.asarray(RMS_UINT32[dataset], dtype="<u4").view("<f4")
    design /= rms
    return design


@lru_cache(maxsize=len(DATASETS))
def design_bytes(dataset):
    """Regenerate the normalized event-delay matrix and check its NPY hash."""
    buffer = io.BytesIO()
    np.save(buffer, _event_delay_design(dataset), allow_pickle=False)
    payload = buffer.getvalue()
    expected = json.loads(array_reference_bytes())["datasets"][dataset]["design_sha256"]
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"{dataset} design SHA-256 mismatch (expected {expected}, got {actual})")
    return payload


def _save_if_missing(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing reference differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_path = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as temporary_file:
            temporary_file.write(payload)
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Existing reference differs: {path}")
    finally:
        os.unlink(temporary_path)


def materialize(destination):
    """Write the runtime references to a work directory and return its path."""
    destination = Path(destination).resolve()
    package = Path(__file__).resolve().parents[1]
    if destination.is_relative_to(package):
        raise ValueError("Choose a work directory outside the reproduction source folder")
    for dataset in DATASETS:
        folder = destination / "inputs" / dataset
        buffer = io.BytesIO()
        np.savez(buffer, **label_arrays(dataset))
        _save_if_missing(folder / "processed_manifest.json", manifest_bytes(dataset))
        _save_if_missing(folder / "design.npy", design_bytes(dataset))
        _save_if_missing(folder / "labels.npz", buffer.getvalue())
    _save_if_missing(destination / "preprocessing" / "array_reference.json", array_reference_bytes())
    return destination
