import atexit
from collections.abc import Sequence
import csv
import functools
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
from pymatgen.core.structure import Structure
import torch
from torch.utils.data import Dataset

Graph = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Item = tuple[Graph, torch.Tensor, str]


def collate_pool(
    dataset_list: list[Item],
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, list[str]]:
    """
    Collate a list of dataset items into one batch.

    Args:
        dataset_list (list): Items `((atom_fea, nbr_fea, nbr_fea_idx), target, cif_id)` as
            returned by `CIFData`, with `n_i` atoms and `M` neighbors per atom.

    Returns:
        tuple: `((atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx), target, cif_ids)` where

            - atom_fea (torch.Tensor): shape (N, orig_atom_fea_len), all atoms of the batch
            - nbr_fea (torch.Tensor): shape (N, M, nbr_fea_len), bond features of each atom's neighbors
            - nbr_fea_idx (torch.LongTensor): shape (N, M), neighbor indices into the batch
            - crystal_atom_idx (torch.LongTensor): shape (N,), the crystal of each atom, sorted ascending
            - target (torch.Tensor): shape (B, 1)
            - cif_ids (list[str]): the ID of each crystal
    """
    graphs, targets, ids = zip(*dataset_list)
    atoms, bonds, neighbors = zip(*graphs)
    sizes = [len(a) for a in atoms]
    # Shift each crystal's local neighbor indices into the concatenated batch.
    offsets = accumulate(sizes, initial=0)
    indices = torch.cat([idx + start for idx, start in zip(neighbors, offsets)])
    membership = torch.from_numpy(
        np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    )
    batch = torch.cat(atoms), torch.cat(bonds), indices, membership
    return batch, torch.stack(targets), list(ids)


def batch_to_device(batch, device) -> tuple[torch.Tensor, ...]:
    """
    Move the batch tensors produced by `collate_pool` to a device.

    Args:
        batch (tuple[torch.Tensor, ...]): (atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx)
        device (torch.device | str): Target device.

    Returns:
        tuple[torch.Tensor, ...]: The same tensors on `device`.
    """
    return tuple(t.to(device) for t in batch)


class GaussianDistance:
    """
    Expands interatomic distances (in angstrom) in a Gaussian basis.

    Args:
        dmin (float): Center of the first Gaussian.
        dmax (float): Center of the last Gaussian.
        step (float): Spacing between consecutive centers.
        var (float | None): Variance of each Gaussian. Defaults to `step`.
    """

    def __init__(self, dmin, dmax, step, var=None):
        if not 0 < step < dmax - dmin or (var is not None and var <= 0):
            raise ValueError("Expected 0 < step < dmax - dmin and a positive width.")
        self.filter = np.arange(dmin, dmax + step, step)
        self.var = step if var is None else var

    def expand(self, distances) -> np.ndarray:
        """
        Project distances onto the Gaussian basis.

        Args:
            distances (np.ndarray): Interatomic distances of any shape.

        Returns:
            np.ndarray: `distances.shape + (len(filter),)` basis values.
        """
        return np.exp(-((distances[..., np.newaxis] - self.filter) ** 2) / self.var**2)


class AtomInitializer:
    """
    Atom feature vectors read from an `atom_init.json` file, a dictionary mapping
    atomic numbers to feature vectors.

    Args:
        elem_embedding_file (str): Path to the JSON file.
    """

    def __init__(self, elem_embedding_file):
        with open(elem_embedding_file) as f:
            elem_embedding = json.load(f)
        self._embedding = {
            int(number): np.array(vector, dtype=float)
            for number, vector in elem_embedding.items()
        }

    def get_atom_fea(self, atom_type):
        """
        Return the feature vector of an atomic number.

        Args:
            atom_type (int): Atomic number.
        """
        return self._embedding[atom_type]


def _neighbors(crystal, cif_id, gdf, max_num_nbr, radius):
    """Take the closest periodic neighbors, preserving pymatgen's order for ties."""
    centers, neighbors, _, distances = crystal.get_neighbor_list(radius)
    counts = np.bincount(centers, minlength=len(crystal))
    if (counts < max_num_nbr).any():
        warnings.warn(
            f"{cif_id} has too few neighbors. Consider increasing the radius.",
            stacklevel=2,
        )
    # Gather only the first max_num_nbr entries of each sorted neighborhood.
    order = np.lexsort((distances, centers))
    starts = np.cumsum(counts) - counts
    ranks = np.arange(max_num_nbr)
    valid = ranks < counts[:, None]
    chosen = order[(starts[:, None] + ranks)[valid]]
    nbr_fea_idx = np.zeros(valid.shape, dtype=np.int64)
    nbr_dist = np.full(valid.shape, radius + 1.0)
    nbr_fea_idx[valid] = neighbors[chosen]
    nbr_dist[valid] = distances[chosen]
    bonds = torch.as_tensor(gdf.expand(nbr_dist), dtype=torch.float32)
    return bonds, torch.from_numpy(nbr_fea_idx)


def _cif_ids(folder: Path) -> list[str]:
    return sorted(
        p.stem for p in folder.glob("*.cif") if p.suffix == ".cif" and p.is_file()
    )


def _read_id_prop(path: str | Path) -> list[tuple[str, float]]:
    """Read literal CIF identifiers and numeric targets, including NaN for prediction."""
    rows: list[tuple[str, float]] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            location = f"{path}:{reader.line_num}"
            if len(row) != 2:
                raise ValueError(f"{location}: expected a CIF ID and a target")
            cif_id, value = row
            # A CIF ID is a filename stem, even when the CSV came from another OS.
            if (
                not cif_id.strip()
                or cif_id in {".", ".."}
                or any(char in cif_id for char in "/\\:\0")
            ):
                raise ValueError(f"{location}: invalid CIF ID {cif_id!r}")
            key = os.path.normcase(cif_id)
            if key in seen:
                raise ValueError(f"{location}: duplicate CIF ID {cif_id!r}")
            seen.add(key)
            try:
                target = float(value)
            except ValueError as exc:
                raise ValueError(f"{location}: invalid target {value!r}") from exc
            if abs(target) > torch.finfo(torch.float32).max:
                raise ValueError(f"{location}: target exceeds the finite float32 range")
            rows.append((cif_id, target))
    return rows


class CIFData(Dataset):
    """
    Graphs from a CIF directory, one pymatgen Structure or a sequence of them.

    - `atom_init.json`: the initialization vector of each element.
    - `ID.cif`: one CIF file per crystal, where `ID` is the unique ID of the crystal.
    - `id_prop.csv` (optional): two columns, the ID of each crystal and the value of its
      target property. Without it every CIF file in the directory is loaded with a NaN
      target, which is all that prediction needs.

    In-memory structures must be nonempty and ordered. They use bundled atom
    features, positional IDs and NaN targets. Reuse the dataset across models
    to share its graph cache. Treat inputs as immutable for its lifetime.

    Args:
        root_dir: A dataset directory, a Structure or a sequence of structures.
        max_num_nbr (int): Maximum number of neighbors per atom in the crystal graph.
        radius (float): Cutoff radius for the neighbor search.
        dmin (float): Center of the first Gaussian of the distance expansion.
        step (float): Spacing of the Gaussian centers.
        cache_size (int | None): Number of parsed crystals kept in memory. None (default)
            keeps all of them, 0 disables the cache.

    Each item is `((atom_fea, nbr_fea, nbr_fea_idx), target, cif_id)`:

        atom_fea (torch.Tensor): shape (n_i, atom_fea_len)
        nbr_fea (torch.Tensor): shape (n_i, M, nbr_fea_len)
        nbr_fea_idx (torch.LongTensor): shape (n_i, M)
        target (torch.Tensor): shape (1,)
        cif_id (str): the ID of the crystal
    """

    def __init__(
        self,
        root_dir: str | os.PathLike[str] | Structure | Sequence[Structure],
        max_num_nbr=12,
        radius=8,
        dmin=0,
        step=0.2,
        cache_size=None,
    ):
        if max_num_nbr < 1 or radius <= 0:
            raise ValueError("max_num_nbr and radius must be positive")
        if cache_size is not None and cache_size < 0:
            raise ValueError("cache_size must be nonnegative")
        if isinstance(root_dir, Structure):
            root_dir = [root_dir]
        self.root_dir = root_dir
        self.max_num_nbr, self.radius = max_num_nbr, radius
        if isinstance(root_dir, (str, os.PathLike)):
            folder = Path(root_dir)
            if not folder.is_dir():
                raise NotADirectoryError(f"{folder} is not a directory")
            labels = folder / "id_prop.csv"
            self.id_prop_data = (
                _read_id_prop(labels)
                if labels.is_file()
                else [(cif_id, math.nan) for cif_id in _cif_ids(folder)]
            )
        else:
            folder = Path(__file__).parent / "asset"
            self.id_prop_data = [(str(i), math.nan) for i in range(len(root_dir))]
        self.ari = AtomInitializer(folder / "atom_init.json")
        self.gdf = GaussianDistance(dmin=dmin, dmax=radius, step=step)
        self.cache_size = cache_size

    def __len__(self):
        return len(self.id_prop_data)

    def __getitem__(self, index: int) -> Item:
        return self._cache_load(index)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __getstate__(self):
        # The lru_cache wrapper around a bound method is not picklable; drop
        # it so instances survive spawn-based DataLoader workers.
        state = self.__dict__.copy()
        state.pop("_cache_load", None)
        return state

    @functools.cached_property
    def _cache_load(self):
        return functools.lru_cache(maxsize=self.cache_size)(self._load_item)

    def structure(self, index: int) -> Structure:
        """Read one structure without constructing its graph."""
        cif_id, _ = self.id_prop_data[index]
        if isinstance(self.root_dir, (str, os.PathLike)):
            crystal = Structure.from_file(os.path.join(self.root_dir, f"{cif_id}.cif"))
        else:
            crystal = self.root_dir[index]
        if not isinstance(crystal, Structure):
            raise TypeError(f"{cif_id}: expected a pymatgen Structure")
        if not crystal or not crystal.is_ordered:
            raise ValueError(f"{cif_id}: expected a nonempty, ordered structure")
        return crystal

    def _load_item(self, index: int) -> Item:
        crystal = self.structure(index)
        cif_id, target = self.id_prop_data[index]
        edges = _neighbors(crystal, cif_id, self.gdf, self.max_num_nbr, self.radius)
        atoms = np.stack([self.ari.get_atom_fea(z) for z in crystal.atomic_numbers])
        graph = (torch.as_tensor(atoms, dtype=torch.float32), *edges)
        return graph, torch.tensor([target], dtype=torch.float32), cif_id


GraphData = CIFData | list[Item]


def full_set_split(
    full_set_dir: str,
    train_ratio: float,
    valid_ratio: float,
    train_force_dir: str | None = None,
    random_seed: int = 0,
) -> tuple[str, str, str]:
    """
    Split a dataset directory into train, valid and test directories.

    The CIF files are copied into three temporary directories that are removed when
    the process exits. The test set receives whatever the two ratios leave.
    IDs must be unique across the two source directories.

    Args:
        full_set_dir (str): The dataset to split.
        train_ratio (float): Fraction of the dataset used for training.
        valid_ratio (float): Fraction of the dataset used for validation.
        train_force_dir (str | None): A dataset directory whose structures are all added
            to the training set on top of the split.
        random_seed (int): Seed of the shuffle.

    Returns:
        tuple[str, str, str]: The train, valid and test directories.
    """
    if not (train_ratio >= 0 and valid_ratio >= 0 and train_ratio + valid_ratio <= 1):
        raise ValueError(
            "Train and validation ratios must be nonnegative and sum to at most 1."
        )
    rows = _read_id_prop(os.path.join(full_set_dir, "id_prop.csv"))
    df = pd.DataFrame(rows, columns=["cif_id", "property"])
    rng = np.random.default_rng(random_seed)
    df = df.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    n_train, n_valid = int(len(df) * train_ratio), int(len(df) * valid_ratio)
    splits = [
        [(df[:n_train], full_set_dir)],
        [(df[n_train : n_train + n_valid], full_set_dir)],
        [(df[n_train + n_valid :], full_set_dir)],
    ]
    if train_force_dir is not None:
        forced = _read_id_prop(os.path.join(train_force_dir, "id_prop.csv"))
        full_ids = {os.path.normcase(cif_id) for cif_id, _ in rows}
        for cif_id, _ in forced:
            if os.path.normcase(cif_id) in full_ids:
                raise ValueError(f"Full and forced training sets overlap at {cif_id!r}")
        df_force = pd.DataFrame(forced, columns=["cif_id", "property"])
        splits[0].append((df_force, train_force_dir))

    temp_dirs = []
    for parts in splits:
        temp_dir = tempfile.mkdtemp()
        atexit.register(shutil.rmtree, temp_dir, ignore_errors=True)
        for part, source_dir in parts:
            for cif_id in part["cif_id"]:
                shutil.copy(os.path.join(source_dir, f"{cif_id}.cif"), temp_dir)
        pd.concat([part for part, _ in parts]).to_csv(
            os.path.join(temp_dir, "id_prop.csv"),
            index=False,
            header=False,
            na_rep="nan",
        )
        shutil.copy(os.path.join(full_set_dir, "atom_init.json"), temp_dir)
        temp_dirs.append(temp_dir)
    return temp_dirs[0], temp_dirs[1], temp_dirs[2]
