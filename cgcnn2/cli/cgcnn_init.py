"""Prepare a CIF directory for CGCNN."""

import argparse
from importlib.resources import files
from pathlib import Path


def _confirm(path: Path) -> bool:
    if not path.exists():
        return True
    answer = input(f"{path} already exists. Overwrite? (y/n) ")
    return answer.strip().lower() in ("y", "yes")


def atom_gen() -> None:
    """Copy the bundled atom features to atom_init.json in the current directory."""
    argparse.ArgumentParser(description=atom_gen.__doc__).parse_args()
    path = Path("atom_init.json")
    if _confirm(path):
        source = files("cgcnn2") / "asset" / path.name
        try:
            path.write_bytes(source.read_bytes())
        except OSError as exc:
            raise SystemExit(f"Could not copy {path}: {exc}") from exc


def id_gen() -> None:
    """Write id_prop.csv with each CIF filename stem and a placeholder target of 0."""
    argparse.ArgumentParser(description=id_gen.__doc__).parse_args()
    if _confirm(Path("id_prop.csv")):
        from cgcnn2.utils import id_prop_gen

        try:
            id_prop_gen(".")
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
