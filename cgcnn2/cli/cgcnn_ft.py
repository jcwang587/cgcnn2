"""Fine-tune a trained CGCNN model on a new dataset."""

import argparse
import logging
from typing import cast

import torch
import torch.nn as nn

from cgcnn2.cli import common
from cgcnn2.utils import (
    load_checkpoint,
    model_from_checkpoint,
    seed_everything,
    standardize_output,
    target_statistics,
)


def build_parser() -> argparse.ArgumentParser:
    parser = common.training_parser(__doc__)
    parser.add_argument(
        "--model-path", "-mp", required=True, help="Checkpoint to fine-tune."
    )
    group = parser.add_argument_group("fine-tuning")
    group.add_argument(
        "-r",
        "--reset",
        action="store_true",
        help="Reinitialize the selected fully connected layers.",
    )
    group.add_argument(
        "--train-last-fc",
        "-tlfc",
        action="store_true",
        help="Apply --lr-fc and --reset only to the output layer. Other layers still train.",
    )
    group.add_argument(
        "--lr-fc",
        "-lrfc",
        type=float,
        default=0.01,
        help="Learning rate for selected layers (default 0.01).",
    )
    group.add_argument(
        "--lr-non-fc",
        "-lrnfc",
        type=float,
        default=0.001,
        help="Learning rate for all other layers (default 0.001).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = common.parse_arguments(build_parser(), argv)
    seed_everything(args.random_seed)
    datasets = common.load_datasets(args)
    checkpoint = load_checkpoint(args.model_path)
    model = model_from_checkpoint(checkpoint, datasets[0]).to(args.device)
    target_stats = target_statistics(datasets[0])

    if args.train_last_fc:
        fc_layers = [model.fc_out]
        logging.info(f"Fine-tuning the output layer with lr {args.lr_fc}.")
    else:
        fc_layers = cast(list[nn.Linear], [model.conv_to_fc, *model.fcs, model.fc_out])
        logging.info(f"Fine-tuning all fully connected layers with lr {args.lr_fc}.")
    if args.reset:
        logging.info("Reinitializing the fine-tuned layers.")
        for layer in fc_layers:
            layer.reset_parameters()
    else:
        # Convert the loaded output layer from original units to standardized targets.
        standardize_output(model, target_stats)
    fc_params = [param for layer in fc_layers for param in layer.parameters()]
    fc_set = set(fc_params)
    other_params = [p for p in model.parameters() if p not in fc_set]
    optimizer = torch.optim.Adam(
        [
            {"params": fc_params, "lr": args.lr_fc},
            {"params": other_params, "lr": args.lr_non_fc},
        ]
    )
    # Preserve the architecture of the source checkpoint.
    common.run_training(
        args, datasets, model, optimizer, checkpoint["args"], target_stats
    )


if __name__ == "__main__":
    main()
