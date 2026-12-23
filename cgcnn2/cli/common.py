"""Shared command-line options and training workflow."""

import argparse
import logging
import math
import os
from pathlib import Path
from pprint import pformat

import torch
from torch.utils.data import DataLoader

from cgcnn2.data import CIFData, collate_pool, full_set_split
from cgcnn2.model import CrystalGraphConvNet
from cgcnn2.utils import cgcnn_test, setup_logging, train


def _epoch_count(value: str) -> int:
    """Allow scientific notation in job scripts without truncating fractions."""
    count = float(value)
    if not count.is_integer() or count < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return int(count)


def training_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    data = parser.add_argument_group(
        "dataset",
        "Use --full-set or supply all three split directories. The test set takes the remaining fraction.",
    )
    data.add_argument("--full-set", "-as", help="Dataset directory to split.")
    data.add_argument("--train-set", "-trs", help="Training directory.")
    data.add_argument("--valid-set", "-vs", help="Validation directory.")
    data.add_argument("--test-set", "-ts", help="Test directory.")
    data.add_argument(
        "--train-ratio",
        "-trr",
        type=float,
        default=0.6,
        help="Training fraction (0.6).",
    )
    data.add_argument(
        "--valid-ratio",
        "-vr",
        type=float,
        default=0.2,
        help="Validation fraction (0.2).",
    )
    # Older job scripts may also specify the expected remainder.
    data.add_argument("--test-ratio", "-tr", type=float, help=argparse.SUPPRESS)
    data.add_argument(
        "--cache-size",
        "-cs",
        type=int,
        help="Training graphs to cache (all by default, 0 disables).",
    )

    group = parser.add_argument_group("training")
    group.add_argument(
        "-e",
        "--epochs",
        "--epoch",
        dest="epoch",
        type=_epoch_count,
        default=1000,
        help="Maximum epochs (default %(default)s).",
    )
    group.add_argument(
        "--stop-patience",
        "-sp",
        type=_epoch_count,
        help="Stop after N epochs without improvement (default off).",
    )
    group.add_argument(
        "--lr-patience",
        "-lrp",
        type=_epoch_count,
        default=0,
        help="Reduce the learning rate after a plateau (0 disables).",
    )
    group.add_argument(
        "--lr-factor", "-lrf", type=float, default=0.5, help="Rate multiplier (0.5)."
    )
    group.add_argument(
        "--random-seed",
        "-rs",
        type=int,
        default=42,
        help="Seed for weights and batch order (default %(default)s). The split uses a fixed seed.",
    )
    add_runtime_arguments(parser)
    advanced = parser.add_argument_group("specialized training")
    advanced.add_argument(
        "--train-force-set",
        "-trfs",
        help="Include every CIF from this directory in the training split.",
    )
    advanced.add_argument(
        "--bias-temperature",
        "-bt",
        type=float,
        default=-1.0,
        help="Weight loss and validation errors by exp(-target / temperature) for positive temperatures.",
    )
    return parser


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("runtime and output")
    group.add_argument(
        "--device", help="Torch device (default cuda if available, else cpu)."
    )
    group.add_argument(
        "-b",
        "--batch-size",
        "-bs",
        type=int,
        default=256,
        help="Crystals per batch (256).",
    )
    group.add_argument(
        "-j", "--workers", type=int, default=0, help="DataLoader workers (default 0)."
    )
    group.add_argument(
        "--job-id",
        "-ji",
        default=str(os.getpid()),
        help="Suffix of output_<job-id> (default process ID).",
    )


def parse_arguments(
    parser: argparse.ArgumentParser, argv: list[str] | None = None
) -> argparse.Namespace:
    """Check command-line arguments before any data loading or training."""
    args = parser.parse_args(argv)
    try:
        args.device = torch.device(
            args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
    except RuntimeError as exc:
        parser.error(str(exc))
    if (
        args.device.type == "cuda"
        and (args.device.index or 0) >= torch.cuda.device_count()
    ):
        parser.error(f"CUDA device {args.device} is unavailable")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers must be nonnegative")
    if hasattr(args, "epoch") and args.epoch < 1:
        parser.error("--epochs must be at least 1")
    if args.full_set and hasattr(args, "train_ratio"):
        remainder = 1 - (args.train_ratio + args.valid_ratio)
        if args.test_ratio is None:
            args.test_ratio = remainder
        if not (
            args.test_ratio > 0
            and math.isclose(args.test_ratio, remainder, abs_tol=1e-6)
        ):
            parser.error(
                "Test ratio must be positive and all three ratios must sum to 1."
            )
    setup_logging()
    logging.info("Parsed arguments:\n%s", pformat(vars(args)))
    return args


def load_datasets(args: argparse.Namespace) -> tuple[CIFData, CIFData, CIFData]:
    """Use three directories or split one full dataset."""
    directories = args.train_set, args.valid_set, args.test_set
    if args.full_set and not any(directories):
        train_dir, valid_dir, test_dir = full_set_split(
            args.full_set, args.train_ratio, args.valid_ratio, args.train_force_set
        )
    elif all(directories) and not args.full_set:
        if args.train_force_set:
            raise SystemExit("--train-force-set requires --full-set.")
        train_dir, valid_dir, test_dir = directories
    else:
        raise SystemExit(
            "Provide either --full-set or all of --train-set, --valid-set and --test-set."
        )
    datasets = (
        CIFData(train_dir, cache_size=args.cache_size),
        CIFData(valid_dir),
        CIFData(test_dir),
    )
    for name, dataset in zip(("Training", "Validation", "Test"), datasets):
        if not len(dataset):
            raise ValueError(f"{name} set is empty. Check dataset sizes and ratios.")
        if name != "Test" and any(
            not math.isfinite(value) for _, value in dataset.id_prop_data
        ):
            raise ValueError(f"{name} requires a finite target for every structure.")
    return datasets


def make_loader(
    dataset: CIFData, args: argparse.Namespace, shuffle: bool = False
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        collate_fn=collate_pool,
        pin_memory=args.device.type == "cuda",
    )


def run_training(
    args: argparse.Namespace,
    datasets: tuple[CIFData, CIFData, CIFData],
    model: CrystalGraphConvNet,
    optimizer: torch.optim.Optimizer,
    checkpoint_args: dict,
    target_stats: tuple[float, float],
) -> None:
    """Train or fine-tune, then evaluate the best checkpoint on the test set."""
    training, validation, test = datasets
    output = Path(f"output_{args.job_id}")
    output.mkdir(parents=True, exist_ok=True)
    scheduler = None
    if args.lr_patience:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=args.lr_factor, patience=args.lr_patience
        )
    train(
        model,
        make_loader(training, args, shuffle=True),
        make_loader(validation, args),
        optimizer,
        args.device,
        epochs=args.epoch,
        checkpoint_path=str(output / "best_model.ckpt"),
        checkpoint_args=checkpoint_args,
        target_stats=target_stats,
        scheduler=scheduler,
        stop_patience=args.stop_patience or None,
        bias_temperature=args.bias_temperature,
    )
    cgcnn_test(
        model,
        make_loader(test, args),
        args.device,
        results_file=str(output / "test_results.csv"),
        plot_file=str(output / "parity_plot.png"),
    )
