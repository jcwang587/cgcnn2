"""Graph construction and reuse for CPU and CUDA prediction."""

from pathlib import Path
import pickle

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest
import torch

from cgcnn2.data import CIFData
from cgcnn2.pretrained_models import BAND_GAP_MODEL, FORMATION_ENERGY_MODEL
from cgcnn2.utils import cgcnn_pred

SAMPLE = Path(__file__).resolve().parents[1] / "examples/data/sample-regression"


def test_structure_input_and_cache():
    files = CIFData(SAMPLE)
    crystal = files.structure(0)
    data = CIFData(crystal)
    assert len(data) == 1
    graph, target, name = data[0]
    assert name == "0" and target.isnan().all()
    torch.testing.assert_close(graph, files[0][0])
    # A spawned DataLoader worker must be able to rebuild a populated cache.
    restored = pickle.loads(pickle.dumps(data))
    torch.testing.assert_close(restored[0][0], graph)
    uncached = CIFData(crystal, cache_size=0)
    assert uncached[0] is not uncached[0]


def test_reuse_graphs_and_save_snapshot(tmp_path):
    files = CIFData(SAMPLE)
    data = CIFData([files.structure(i) for i in range(len(files))])
    path = tmp_path / "graphs.pt"
    torch.save(list(data), path)
    graphs = torch.load(path, weights_only=True, mmap=True)
    assert [item[2] for item in graphs] == list(map(str, range(len(files))))
    misses = data._cache_load.cache_info().misses
    for model in (FORMATION_ENERGY_MODEL, BAND_GAP_MODEL):
        reference = cgcnn_pred(model, SAMPLE)
        for source in (data, graphs):
            result = cgcnn_pred(model, source, batch_size=3)
            for actual, expected in zip(result, reference, strict=True):
                np.testing.assert_allclose(actual, expected, atol=1e-5)
    assert data._cache_load.cache_info().misses == misses


def test_snapshot_rejects_cross_crystal_edges():
    data = CIFData(SAMPLE)
    (atoms, bonds, indices), target, name = data[0]
    bad = indices.clone()
    for index in (-1, len(atoms)):
        # The upper bound would silently select the first atom of the next crystal.
        bad[0, 0] = index
        graphs = [((atoms, bonds, bad), target, name), data[1]]
        with pytest.raises(ValueError, match=f"{name}.*neighbor index"):
            cgcnn_pred(FORMATION_ENERGY_MODEL, graphs)


def test_snapshot_validates_all_graphs_before_batching():
    data = CIFData(SAMPLE)
    (atoms, bonds, indices), target, name = data[1]
    for graph, error in [
        ((atoms, bonds[:, :-1], indices), ValueError),
        ((atoms, bonds[:, :-1], indices[:, :-1]), ValueError),
        ((atoms, bonds, indices.float()), TypeError),
    ]:
        with pytest.raises(error, match=name):
            cgcnn_pred(
                FORMATION_ENERGY_MODEL, [data[0], (graph, target, name)], batch_size=1
            )


def test_invalid_structures():
    lattice = Lattice.cubic(4)
    disordered = Structure(lattice, [{"Si": 0.5, "Ge": 0.5}], [[0, 0, 0]])
    for crystal in (Structure(lattice, [], []), disordered):
        with pytest.raises(ValueError, match="nonempty, ordered"):
            CIFData(crystal)[0]
    with pytest.raises(TypeError, match="pymatgen Structure"):
        CIFData(["invalid"])[0]  # ty: ignore[invalid-argument-type]  # Exercise runtime validation.


def test_periodic_selection_and_padding():
    # Two different sites are equally far from Si. Keep pymatgen's order.
    crystal = Structure(
        Lattice.cubic(5), ["Si", "O", "C"], [[0, 0, 0], [0.25, 0, 0], [-0.25, 0, 0]]
    )
    centers, sites, _, distances = crystal.get_neighbor_list(8)
    for k in (1, 2, 12):
        data = CIFData(crystal, max_num_nbr=k)
        (_, bonds, indices), _, _ = data[0]
        for i in range(len(crystal)):
            nearest = sorted(np.flatnonzero(centers == i), key=distances.__getitem__)[
                :k
            ]
            np.testing.assert_array_equal(indices[i], sites[nearest])
            np.testing.assert_array_equal(
                bonds[i], data.gdf.expand(distances[nearest]).astype("float32")
            )

    sparse = CIFData(Structure(Lattice.cubic(20), ["Si"], [[0, 0, 0]]))
    with pytest.warns(UserWarning, match="too few"):
        (_, bonds, indices), _, _ = sparse[0]
    assert not indices.any()
    expected = sparse.gdf.expand(np.full((1, 12), 9.0))
    np.testing.assert_array_equal(bonds, expected.astype("float32"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reuse_cpu_graphs_for_cuda_prediction():
    data = CIFData(SAMPLE)
    graphs = list(data)
    for model in (FORMATION_ENERGY_MODEL, BAND_GAP_MODEL):
        expected = cgcnn_pred(model, data, device="cuda")
        actual = cgcnn_pred(model, graphs, device="cuda")
        for x, y in zip(expected, actual, strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)
    assert all(t.device.type == "cpu" for graph, _, _ in graphs for t in graph)
