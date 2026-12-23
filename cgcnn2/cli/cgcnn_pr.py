"""Predict material properties and evaluate predictions when targets are available."""

import argparse
from pathlib import Path

from cgcnn2.cli import common
from cgcnn2.data import CIFData
from cgcnn2.utils import cgcnn_test, load_checkpoint, model_from_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--model-path", "-mp", required=True, help="Trained checkpoint."
    )
    parser.add_argument(
        "--full-set", "-as", required=True, help="CIF dataset directory."
    )
    common.add_runtime_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = common.parse_arguments(build_parser(), argv)
    dataset = CIFData(args.full_set)
    model = model_from_checkpoint(load_checkpoint(args.model_path), dataset).to(
        args.device
    )
    output = Path(f"output_{args.job_id}")
    output.mkdir(parents=True, exist_ok=True)
    cgcnn_test(
        model,
        common.make_loader(dataset, args),
        args.device,
        results_file=str(output / "results.csv"),
        plot_file=str(output / "parity_plot.png"),
    )


if __name__ == "__main__":
    main()
