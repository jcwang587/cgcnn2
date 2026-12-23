"""Compare end-to-end prediction with separate and shared graphs for four models."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cgcnn2.data import CIFData
from cgcnn2.pretrained_models import (
    BAND_GAP_MODEL,
    BULK_MODULI_MODEL,
    FORMATION_ENERGY_MODEL,
    SHEAR_MODULI_MODEL,
)
from cgcnn2.utils import cgcnn_pred

SAMPLE = Path(__file__).resolve().parents[1] / "examples/data/sample-regression"
MODELS = (FORMATION_ENERGY_MODEL, BAND_GAP_MODEL, BULK_MODULI_MODEL, SHEAR_MODULI_MODEL)


def predict_all(folder, device, reuse):
    # Start each run with a cold graph cache and include checkpoint loading.
    source = CIFData(folder) if reuse else folder
    return [cgcnn_pred(model, source, device=device) for model in MODELS]


def benchmark(folder, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA is unavailable. Use --device cpu for a CPU benchmark."
            )
        print(torch.cuda.get_device_name(), "CUDA", torch.version.cuda)
    print(f"{len(CIFData(folder))} structures, {len(MODELS)} models, {device}")

    # Check both predictions and descriptors while warming up both paths.
    separate = predict_all(folder, device, False)
    shared = predict_all(folder, device, True)
    errors = np.zeros(2)
    for expected, actual in zip(separate, shared, strict=True):
        for i, (x, y) in enumerate(zip(expected, actual, strict=True)):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)
            errors[i] = max(errors[i], np.abs(x - y).max())
    print(f"Max |delta| (prediction, descriptor) {errors[0]:.2e}, {errors[1]:.2e}")

    times = {"separate": [], "shared": []}
    for run in range(6):
        order = times if run % 2 == 0 else reversed(times)
        for label in order:
            gc.collect()
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            predict_all(folder, device, label == "shared")
            if device == "cuda":
                torch.cuda.synchronize()
            times[label].append(1000 * (perf_counter() - start))

    for label, samples in times.items():
        q1, median, q3 = np.percentile(samples, (25, 50, 75))
        print(f"{label} graphs {median:.2f} ms median, {q3 - q1:.2f} ms IQR")
    print(
        f"End-to-end speedup {np.median(times['separate']) / np.median(times['shared']):.2f}x"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=SAMPLE)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    benchmark(args.folder, args.device)
