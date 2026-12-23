"""Fast end-to-end checks on the sample data (CPU only)."""

from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cgcnn2.cli import cgcnn_ft, cgcnn_pr, cgcnn_tr
from cgcnn2.cli.common import load_datasets, parse_arguments
from cgcnn2.data import CIFData, collate_pool, full_set_split
from cgcnn2.model import ConvLayer, CrystalGraphConvNet
from cgcnn2.pretrained_models import (
    BAND_GAP_MODEL,
    BULK_MODULI_MODEL,
    FORMATION_ENERGY_MODEL,
    SHEAR_MODULI_MODEL,
)
from cgcnn2.utils import (
    cgcnn_pred,
    id_prop_gen,
    load_checkpoint,
    metrics_text,
    model_from_checkpoint,
    plot_hexbin,
    predict,
    standardize_output,
    target_statistics,
    train,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "data" / "sample-regression"


def test_dataset_items_and_cache():
    dataset = CIFData(SAMPLE)
    assert len(dataset) == 10
    (atom_fea, nbr_fea, nbr_fea_idx), target, cif_id = dataset[0]
    n_atoms = atom_fea.shape[0]
    assert atom_fea.shape == (n_atoms, 92)
    assert atom_fea.dtype == torch.float32
    assert nbr_fea.shape == (n_atoms, 12, 41)
    assert nbr_fea_idx.shape == (n_atoms, 12)
    assert nbr_fea_idx.max() < n_atoms
    assert target.shape == (1,) and cif_id == "1000041"
    assert dataset[0] is dataset[0]  # served from the LRU cache
    assert dataset.id_prop_data == CIFData(SAMPLE, cache_size=0).id_prop_data


def test_dataset_without_targets(tmp_path):
    for cif in sorted(SAMPLE.glob("*.cif"))[:3]:
        shutil.copy(cif, tmp_path)
    shutil.copy(SAMPLE / "atom_init.json", tmp_path)
    dataset = CIFData(tmp_path)
    assert [cif_id for cif_id, _ in dataset.id_prop_data] == [
        "1000041",
        "1000050",
        "1101051",
    ]
    assert all(np.isnan(target) for _, target in dataset.id_prop_data)


def test_collate_and_pooling():
    dataset = CIFData(SAMPLE)
    items = [dataset[i] for i in range(3)]
    # CPU graphs must stay on the CPU even if the default device is elsewhere.
    with torch.device("meta"):
        batch, target, cif_ids = collate_pool(items)
    atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx = batch
    sizes = [len(item[0][0]) for item in items]
    assert atom_fea.shape[0] == nbr_fea.shape[0] == nbr_fea_idx.shape[0] == sum(sizes)
    assert crystal_atom_idx.tolist() == [
        i for i, n in enumerate(sizes) for _ in range(n)
    ]
    for i, indices in enumerate(nbr_fea_idx.split(sizes)):
        assert torch.equal(indices - sum(sizes[:i]), items[i][0][2])
    assert target.shape == (3, 1) and len(cif_ids) == 3

    model = CrystalGraphConvNet(92, 41)
    embedded = torch.randn(sum(sizes), 64)
    pooled = model.pooling(embedded, crystal_atom_idx)
    expected = torch.stack([embedded[crystal_atom_idx == i].mean(0) for i in range(3)])
    assert torch.allclose(pooled, expected, atol=1e-6)


def test_descriptors_are_the_pooled_atom_features():
    dataset = CIFData(SAMPLE)
    (atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx), _, _ = collate_pool(
        [dataset[i] for i in range(3)]
    )
    torch.manual_seed(0)
    model = CrystalGraphConvNet(92, 41, atom_fea_len=8, h_fea_len=4).eval()
    with torch.no_grad():
        _, crys_fea = model(atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx)
        atom_out = model.embedding(atom_fea)
        for conv in model.convs:
            atom_out = conv(atom_out, nbr_fea, nbr_fea_idx)
    expected = torch.stack([atom_out[crystal_atom_idx == i].mean(0) for i in range(3)])
    assert torch.allclose(crys_fea, expected, atol=1e-6)


def test_conv_layer_matches_concatenated_linear():
    torch.manual_seed(0)
    n_atoms, n_nbr, atom_fea_len, nbr_fea_len = 50, 12, 16, 7
    layer = ConvLayer(atom_fea_len, nbr_fea_len).eval()
    atom_fea = torch.randn(n_atoms, atom_fea_len)
    nbr_fea = torch.randn(n_atoms, n_nbr, nbr_fea_len)
    nbr_fea_idx = torch.randint(0, n_atoms, (n_atoms, n_nbr))

    # The original formulation: one linear layer over [atom_i, atom_j, bond_ij].
    total = torch.cat(
        [atom_fea.unsqueeze(1).expand(-1, n_nbr, -1), atom_fea[nbr_fea_idx], nbr_fea],
        dim=2,
    )
    gated = layer.fc_full(total)
    gated = layer.bn1(gated.view(-1, 2 * atom_fea_len)).view(n_atoms, n_nbr, -1)
    nbr_filter, nbr_core = gated.chunk(2, dim=2)
    summed = layer.bn2(
        (torch.sigmoid(nbr_filter) * torch.nn.functional.softplus(nbr_core)).sum(1)
    )
    expected = torch.nn.functional.softplus(atom_fea + summed)
    with torch.no_grad():
        assert torch.allclose(
            layer(atom_fea, nbr_fea, nbr_fea_idx), expected, atol=1e-5
        )


def test_training_gradient_matches_v101():
    """Keep the v1.0.1 projection order, including the backward accumulation."""
    torch.manual_seed(42)
    layer = ConvLayer(8, 4)
    atoms = torch.randn(10, 8, requires_grad=True)
    bonds = torch.randn(10, 12, 4)
    indices = torch.randint(10, (10, 12))
    inputs = (atoms, *layer.parameters())

    # Independent reference from the released ConvLayer.
    center, neighbor, bond = layer.fc_full.weight.split([8, 8, 4], dim=1)
    gathered = F.linear(atoms, neighbor).index_select(0, indices.flatten())
    pairs = (
        F.linear(atoms, center, layer.fc_full.bias)[:, None]
        + gathered.view(10, 12, 16)
        + F.linear(bonds, bond)
    )
    gate, core = layer.bn1(pairs.view(-1, 16)).view(10, 12, 16).chunk(2, dim=2)
    messages = (torch.sigmoid(gate) * F.softplus(core)).sum(1)
    reference = F.softplus(atoms + layer.bn2(messages))
    expected = torch.autograd.grad(reference.sum(), inputs)
    actual = torch.autograd.grad(layer(atoms, bonds, indices).sum(), inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "model_path",
    [BAND_GAP_MODEL, BULK_MODULI_MODEL, FORMATION_ENERGY_MODEL, SHEAR_MODULI_MODEL],
)
def test_bundled_models_load_and_predict(model_path):
    checkpoint = load_checkpoint(model_path)
    predictions, descriptors = cgcnn_pred(model_path, SAMPLE)
    assert np.isfinite(predictions).all()
    assert descriptors.shape == (10, checkpoint["args"]["atom_fea_len"])


def test_pretrained_prediction():
    predictions, descriptors = cgcnn_pred(FORMATION_ENERGY_MODEL, SAMPLE)
    assert predictions.shape == (10,) and descriptors.shape == (10, 64)
    assert predictions[0] == pytest.approx(-2.060, abs=1e-3)  # eV/atom
    batched = cgcnn_pred(FORMATION_ENERGY_MODEL, SAMPLE, batch_size=3)
    assert np.allclose(predictions, batched[0], atol=1e-5)
    assert np.allclose(descriptors, batched[1], atol=1e-5)


def test_train_standardizes_targets_and_saves_original_units(tmp_path):
    torch.manual_seed(0)
    dataset = CIFData(SAMPLE)
    loader = DataLoader(dataset, batch_size=5, collate_fn=collate_pool)
    mean, std = target_statistics(dataset)
    hyperparameters = {"atom_fea_len": 8, "n_conv": 3, "h_fea_len": 8, "n_h": 1}
    model = CrystalGraphConvNet(92, 41, **hyperparameters)
    train(
        model,
        loader,
        loader,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        "cpu",
        epochs=3,
        checkpoint_path=str(tmp_path / "best.ckpt"),
        checkpoint_args=hyperparameters,
        target_stats=(mean, std),
    )
    predictions, _, targets, _ = predict(model, loader, "cpu")
    # predictions are in the units of the targets, not standardized
    assert abs(predictions.mean() - mean) < std
    # the model ends with the weights of the checkpoint, selected by validation MAE
    checkpoint = load_checkpoint(tmp_path / "best.ckpt")
    reloaded = model_from_checkpoint(checkpoint, dataset)
    assert np.allclose(predictions, predict(reloaded, loader, "cpu")[0])
    assert checkpoint["best_mae_error"] == pytest.approx(
        np.abs(predictions - targets).mean(), rel=1e-4
    )


def test_standardize_output():
    torch.manual_seed(0)
    dataset = CIFData(SAMPLE)
    loader = DataLoader(dataset, batch_size=10, collate_fn=collate_pool)
    model = CrystalGraphConvNet(92, 41, atom_fea_len=8, h_fea_len=8)
    before = predict(model, loader, "cpu")[0]
    standardize_output(model, (1.5, 0.25))
    after = predict(model, loader, "cpu")[0]
    assert np.allclose(after, (before - 1.5) / 0.25, atol=1e-5)


def test_target_statistics_needs_varying_targets(tmp_path):
    for cif in sorted(SAMPLE.glob("*.cif"))[:3]:
        shutil.copy(cif, tmp_path)
    shutil.copy(SAMPLE / "atom_init.json", tmp_path)
    with pytest.raises(ValueError):  # no id_prop.csv, so the targets are missing
        target_statistics(CIFData(tmp_path))
    # Rounding of the mean can make the computed standard deviation nonzero.
    (tmp_path / "id_prop.csv").write_text("1000041,0.1\n1000050,0.1\n1101051,0.1\n")
    with pytest.raises(ValueError):  # all targets are equal
        target_statistics(CIFData(tmp_path))


def test_cli_train_finetune_predict(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = ["--full-set", str(SAMPLE), "--device", "cpu", "--epoch", "2"]
    cgcnn_tr.main([*common, "--job-id", "tr"])
    checkpoint = torch.load("output_tr/best_model.ckpt", weights_only=True)
    assert set(checkpoint) == {"epoch", "state_dict", "best_mae_error", "args"}
    assert (tmp_path / "output_tr" / "test_results.csv").exists()
    assert (tmp_path / "output_tr" / "parity_plot.png").exists()

    cgcnn_ft.main(
        [
            *common,
            "--model-path",
            "output_tr/best_model.ckpt",
            "--reset",
            "--job-id",
            "ft",
        ]
    )
    assert (tmp_path / "output_ft" / "best_model.ckpt").exists()

    cgcnn_pr.main(
        [
            "--model-path",
            "output_ft/best_model.ckpt",
            "--full-set",
            str(SAMPLE),
            "--device",
            "cpu",
            "--job-id",
            "pr",
        ]
    )
    results = (tmp_path / "output_pr" / "results.csv").read_text().splitlines()
    assert results[0] == "cif_id,true,pred" and len(results) == 11


def test_metrics_text_scales_squared_units():
    df = pd.DataFrame({"true": [0.0, 0.0], "pred": [0.003, -0.003]})  # eV
    text = metrics_text(df, metrics=("mae", "mse", "rmse"), unit="meV", unit_scale=1000)
    assert "MAE}: 3.000" in text and "RMSE}: 3.000" in text and "MSE}: 9.000" in text


def test_metrics_avoid_integer_overflow():
    df = pd.DataFrame({"true": [50_000, 50_000], "pred": [0, 0]}, dtype="int32")
    assert "RMSE}: 50000.000" in metrics_text(df, metrics=("rmse",))


def test_parity_line_preserves_data_limits():
    from matplotlib.figure import Figure

    df = pd.DataFrame({"true": [10, 11], "pred": [10.1, 10.9]})
    ax = Figure().subplots()
    plot_hexbin(df, "Actual", "Predicted", ax=ax)
    assert ax.get_xlim()[0] > 9
    assert ax.get_ylim()[0] > 9


def test_literal_cif_ids_survive_generation_and_split(tmp_path):
    ids = ["001", "1", "NA", "Si.1", "Si.2", "a,b"]
    for cif_id in ids:
        (tmp_path / f"{cif_id}.cif").write_text(cif_id)
    (tmp_path / "ignored.cif").mkdir()
    shutil.copy(SAMPLE / "atom_init.json", tmp_path)
    id_prop_gen(str(tmp_path))
    assert CIFData(tmp_path).id_prop_data == [(name, 0.0) for name in ids]

    forced = tmp_path / "forced"
    forced.mkdir()
    (forced / "002.cif").write_text("002")
    (forced / "id_prop.csv").write_text("002,1.5\n")
    splits = full_set_split(str(tmp_path), 0.5, 0.25, str(forced))
    rows = [CIFData(directory).id_prop_data for directory in splits]
    assert [len(group) for group in rows] == [4, 1, 2]
    assert rows[0][-1] == ("002", 1.5)
    assert sorted(name for group in rows for name, _ in group) == sorted(ids + ["002"])
    for directory, group in zip(splits, rows):
        for name, _ in group:
            assert (Path(directory) / f"{name}.cif").read_text() == name


@pytest.mark.parametrize("bad_id", ["../a", r"..\a", "/a", "C:a", ""])
def test_reject_path_like_ids(tmp_path, bad_id):
    (tmp_path / "id_prop.csv").write_text(f"{bad_id},1\n")
    with pytest.raises(ValueError, match="invalid CIF ID"):
        CIFData(tmp_path)


def test_duplicate_ids_and_forced_overlap_are_rejected(tmp_path):
    (tmp_path / "id_prop.csv").write_text("a,1\na,2\n")
    with pytest.raises(ValueError, match="duplicate CIF ID"):
        full_set_split(str(tmp_path), 0.6, 0.2)
    with pytest.raises(ValueError, match="overlap"):
        full_set_split(str(SAMPLE), 0.6, 0.2, str(SAMPLE))


@pytest.mark.parametrize("ratios", [(-0.1, 0.2), (0.8, 0.3), (0.6, float("nan"))])
def test_invalid_ratios(ratios):
    with pytest.raises(ValueError, match="ratios"):
        full_set_split(str(SAMPLE), *ratios)


def test_cli_split_and_epoch_validation():
    parser = cgcnn_tr.build_parser()
    base = ["--full-set", str(SAMPLE), "--train-ratio", "0.7"]
    args = parse_arguments(parser, [*base, "--epoch", "1e3", "--stop-patience", "1e2"])
    assert (args.epoch, args.stop_patience) == (1000, 100)
    assert args.test_ratio == pytest.approx(0.1)
    for flag, value in [("--epoch", "0"), ("--epoch", "1.5"), ("--test-ratio", "0.5")]:
        with pytest.raises(SystemExit):
            parse_arguments(parser, [*base, flag, value])
    with pytest.raises(ValueError, match="Validation set is empty"):
        load_datasets(parse_arguments(parser, [*base, "--valid-ratio", "0.01"]))


def test_cli_training_options():
    parser = cgcnn_tr.build_parser()
    common = ["--full-set", str(SAMPLE), "--device", "cpu"]
    current = parse_arguments(
        parser, [*common, "--epochs", "2", "-b", "8", "--lr", "0.02"]
    )
    legacy = parse_arguments(
        parser, [*common, "--epoch", "2", "-bs", "8", "-lr", "0.02"]
    )
    assert current == legacy
    for option, value in [
        ("--batch-size", "0"),
        ("--workers", "-1"),
        ("--device", "invalid"),
    ]:
        with pytest.raises(SystemExit):
            parse_arguments(parser, [*common, option, value])


def test_target_out_of_float32_range(tmp_path):
    (tmp_path / "id_prop.csv").write_text("sample,1e40\n")
    with pytest.raises(ValueError, match="float32"):
        CIFData(tmp_path)


def test_cli_requires_validation_labels_but_allows_unlabelled_test_data(tmp_path):
    shutil.copy(SAMPLE / "atom_init.json", tmp_path)
    shutil.copy(SAMPLE / "1000041.cif", tmp_path)
    base = ["--train-set", str(SAMPLE), "--test-set", str(tmp_path), "--valid-set"]
    with pytest.raises(ValueError, match="Validation requires a finite target"):
        load_datasets(parse_arguments(cgcnn_tr.build_parser(), [*base, str(tmp_path)]))
    _, _, test = load_datasets(
        parse_arguments(cgcnn_tr.build_parser(), [*base, str(SAMPLE)])
    )
    assert np.isnan(test.id_prop_data[0][1])


@pytest.mark.parametrize("epochs, message", [(0, "epoch"), (1, "validation MAE")])
def test_failed_training_never_loads_a_stale_checkpoint(tmp_path, epochs, message):
    path = tmp_path / "best.ckpt"
    path.write_bytes(b"from a previous run")
    dataset = CIFData(SAMPLE)
    validation = CIFData(SAMPLE)
    validation.id_prop_data = [("1000041", float("nan"))]
    model = CrystalGraphConvNet(92, 41, atom_fea_len=8, h_fea_len=8)
    with pytest.raises(ValueError, match=message):
        train(
            model,
            DataLoader(dataset, batch_size=10, collate_fn=collate_pool),
            DataLoader(validation, collate_fn=collate_pool),
            torch.optim.Adam(model.parameters()),
            "cpu",
            epochs=epochs,
            checkpoint_path=str(path),
            checkpoint_args={},
            target_stats=target_statistics(dataset),
        )
    assert path.read_bytes() == b"from a previous run"


@pytest.mark.parametrize("targets", [[1.0], [1.0, 1.0]])
def test_r2_undefined_for_constant_targets(targets):
    df = pd.DataFrame({"true": targets, "pred": [0.0] * len(targets)})
    with np.errstate(divide="raise", invalid="raise"):
        assert "R^2: nan" in metrics_text(df)
