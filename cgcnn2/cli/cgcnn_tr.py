"""Train a CGCNN model from scratch."""

import argparse

import torch

from cgcnn2.cli import common
from cgcnn2.model import CrystalGraphConvNet
from cgcnn2.utils import input_feature_lengths, seed_everything, target_statistics


def build_parser() -> argparse.ArgumentParser:
    parser = common.training_parser(__doc__)
    parser.add_argument(
        "--learning-rate",
        "--lr",
        "-lr",
        type=float,
        default=0.01,
        help="Adam learning rate (default 0.01).",
    )
    model = parser.add_argument_group("model")
    model.add_argument(
        "--atom-fea-len", type=int, default=64, help="Features per atom (default 64)."
    )
    model.add_argument(
        "--n-conv", type=int, default=3, help="Convolutional layers (default 3)."
    )
    model.add_argument(
        "--h-fea-len",
        type=int,
        default=128,
        help="Features after pooling (default 128).",
    )
    model.add_argument(
        "--n-h", type=int, default=1, help="Hidden layers after pooling (default 1)."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = common.parse_arguments(parser, argv)
    if min(args.atom_fea_len, args.n_conv, args.h_fea_len, args.n_h) < 1:
        parser.error("Model dimensions and layer counts must be positive.")
    seed_everything(args.random_seed)
    datasets = common.load_datasets(args)
    model = CrystalGraphConvNet(
        *input_feature_lengths(datasets[0]),
        atom_fea_len=args.atom_fea_len,
        n_conv=args.n_conv,
        h_fea_len=args.h_fea_len,
        n_h=args.n_h,
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    common.run_training(
        args, datasets, model, optimizer, vars(args), target_statistics(datasets[0])
    )


if __name__ == "__main__":
    main()
