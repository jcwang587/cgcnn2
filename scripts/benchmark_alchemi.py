"""Standalone NVIDIA ALCHEMI experiment for small crystals.

Run with CUDA PyTorch, nvalchemi-toolkit-ops 0.6.0 and warp-lang 1.20.1.
Time graph construction and CUDA prediction, excluding model load and warmup.
"""

from importlib import import_module
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from pymatgen.core import Lattice, Structure
import torch
from torch.utils.data import DataLoader

from cgcnn2.data import CIFData, Item, _neighbors, collate_pool
from cgcnn2.pretrained_models import (
    BAND_GAP_MODEL,
    BULK_MODULI_MODEL,
    FORMATION_ENERGY_MODEL,
    SHEAR_MODULI_MODEL,
)
from cgcnn2.utils import load_checkpoint, model_from_checkpoint, predict


def build_graphs(
    dataset: CIFData, batch_size: int = 256, device: str | torch.device = "cuda"
) -> list[Item]:
    """Build graphs in dataset order, recomputing ambiguous crystals with pymatgen."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("ALCHEMI graph construction requires CUDA")
    try:
        ops = import_module("nvalchemiops.torch.neighbors")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Install nvalchemi-toolkit-ops and warp-lang to build CUDA graphs."
        ) from exc
    items = []
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        items.extend(_batch(dataset, indices, device, ops))
    return items


def _batch(data, indices, device, ops):
    crystals = [data.structure(i) for i in indices]
    sizes = [len(c) for c in crystals]
    starts = np.cumsum([0] + sizes)
    k = data.max_num_nbr
    # ALCHEMI returns unsorted periodic images. Buffer capacity is not a top-k.
    neighbors, counts, _, distances = ops.batch_naive_neighbor_list(
        torch.as_tensor(
            np.concatenate([c.cart_coords for c in crystals]), device=device
        ),
        cutoff=data.radius + 1e-8,
        cell=torch.as_tensor(
            np.stack([c.lattice.matrix for c in crystals]), device=device
        ),
        pbc=torch.tensor([c.lattice.pbc for c in crystals], device=device),
        batch_ptr=torch.tensor(starts, dtype=torch.int32, device=device),
        max_atoms_per_system=max(sizes),
        max_neighbors=max(512, k + 1),
        return_distances=True,
        strategy="scalar",
    )
    distances.masked_fill_(neighbors == sum(sizes), torch.inf)
    nearest, order = distances.topk(k, largest=False)
    ids = neighbors.gather(1, order)
    fallback = (counts < k) | (counts >= neighbors.size(1))
    fallback |= nearest[:, -1] >= data.radius - 1e-8
    # topk can reorder equal distances. Preserve pymatgen's site order both
    # within the selected shell and across its boundary, including all images.
    tied = nearest[:, 1:] - nearest[:, :-1] <= 1e-8
    fallback |= (tied & (ids[:, 1:] != ids[:, :-1])).any(1)
    boundary = (distances - nearest[:, -1:]).abs() <= 1e-8
    fallback |= (boundary & (neighbors != ids[:, -1:])).any(1)
    centers = torch.as_tensor(data.gdf.filter, device=device)
    bonds = torch.exp(-((nearest[..., None] - centers) ** 2) / data.gdf.var**2)
    bond_rows = bonds.float().cpu().split(sizes)
    id_rows = ids.long().cpu().split(sizes)
    fallback = fallback.cpu().numpy()

    for row, i in enumerate(indices):
        crystal = crystals[row]
        name, target = data.id_prop_data[i]
        if fallback[starts[row] : starts[row + 1]].any():
            edges = _neighbors(crystal, name, data.gdf, k, data.radius)
        else:
            edges = bond_rows[row], id_rows[row] - int(starts[row])
        atoms = np.stack([data.ari.get_atom_fea(z) for z in crystal.atomic_numbers])
        graph = (torch.as_tensor(atoms, dtype=torch.float32), *edges)
        yield graph, torch.tensor([target], dtype=torch.float32), name


def elapsed_ms(fn):
    fn()
    times = []
    for _ in range(7):
        torch.cuda.synchronize()
        start = perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
    return median(times)


def infer(model, graphs):
    loader = DataLoader(graphs, batch_size=256, collate_fn=collate_pool)
    return predict(model, loader, "cuda")[:2]


def check_graphs(data, batch_size=256):
    reference = list(data)
    accelerated = build_graphs(data, batch_size)
    # A change in neighbor order can be hidden by a small prediction error.
    for expected, actual in zip(reference, accelerated, strict=True):
        assert expected[2] == actual[2]
        torch.testing.assert_close(
            actual[:2], expected[:2], rtol=1e-5, atol=1e-5, equal_nan=True
        )
    return reference, accelerated


def check_periodic_neighbors():
    # Normal, overflowing and sparse neighborhoods, followed by ties inside
    # and across the selected shell. The sparse cell triggers a padding warning.
    cells = [Structure(Lattice.cubic(a), ["Si"], [[0, 0, 0]]) for a in (3, 1.4, 20)]
    check_graphs(CIFData(cells))
    tied = Structure(
        Lattice.cubic(5), ["Si", "O", "C"], [[0, 0, 0], [0.25, 0, 0], [-0.25, 0, 0]]
    )
    for k in (1, 2):
        check_graphs(CIFData([cells[0], tied, cells[0]], max_num_nbr=k), batch_size=2)


def compare(label, data, models):
    reference, accelerated = check_graphs(data)
    errors = np.zeros(2)
    for model in models:
        for i, (x, y) in enumerate(
            zip(infer(model, reference), infer(model, accelerated))
        ):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)
            errors[i] = max(errors[i], np.abs(x - y).max())

    pymatgen = elapsed_ms(lambda: infer(models[0], data))
    alchemi = elapsed_ms(lambda: infer(models[0], build_graphs(data)))
    cached = elapsed_ms(lambda: infer(models[0], reference))
    print(
        f"{label:20} pymatgen {pymatgen:7.2f} ms   ALCHEMI {alchemi:7.2f} ms   "
        f"{pymatgen / alchemi:.2f}x   reused {cached:6.2f} ms   "
        f"max |delta| (prediction, descriptor) {errors[0]:.2e}, {errors[1]:.2e}"
    )


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA.")
    print(torch.cuda.get_device_name(), torch.__version__, "CUDA", torch.version.cuda)
    print(
        "Graph preparation and CUDA prediction, median of 7 runs excluding model load."
    )
    check_periodic_neighbors()
    folder = Path(__file__).resolve().parents[1] / "examples/data/sample-regression"
    files = CIFData(folder, cache_size=0)
    paths = (
        FORMATION_ENERGY_MODEL,
        BAND_GAP_MODEL,
        SHEAR_MODULI_MODEL,
        BULK_MODULI_MODEL,
    )
    models = [
        model_from_checkpoint(load_checkpoint(p), files).eval().cuda() for p in paths
    ]
    crystals = [files.structure(i) for i in range(len(files))]
    repeated = [crystals[i % len(crystals)].copy() for i in range(256)]
    compare("10 CIFs", files, models)
    compare("10 parsed", CIFData(crystals, cache_size=0), models)
    compare("256 repeated", CIFData(repeated, cache_size=0), models)
    rng = np.random.default_rng(42)
    for crystal in repeated:
        for i in range(len(crystal)):
            crystal.translate_sites([i], rng.normal(0, 0.02, 3), frac_coords=False)
    compare("256 perturbed", CIFData(repeated, cache_size=0), models)
