# Usage

## Command line

Run these examples from the repository root. Each job writes its results to `output_<job-id>/`.

```bash
cgcnn-tr --full-set examples/data/sample-regression --epochs 10 --lr 0.01 --job-id train
cgcnn-pr --model-path output_train/best_model.ckpt --full-set examples/data/sample-regression --job-id predict
cgcnn-ft --model-path output_train/best_model.ckpt --full-set examples/data/sample-regression --epochs 5 --job-id tune
```

The sample demonstrates the commands. Use an independent test set to assess generalization. Run each command with `--help` for its options. Use `atom-gen` inside a dataset directory to copy the bundled features. `id-gen` creates placeholder targets of zero. Replace those values before training, or omit `id_prop.csv` for unlabeled prediction.

For a single prediction pass over many CIF files, try `cgcnn-pr` with `--workers 4` (`num_workers=4` in `cgcnn_pred`). Workers parse CIFs and build graphs in parallel on the CPU. Compare the total runtime with the default of 0 on your machine. Each worker starts a separate process with its own cache, so keep 0 for small datasets or to reuse cached graphs across models or training epochs.

The CLIs still generate a parity plot when every target is available. In v1.1, remove `--axis-limits` (`-al`), `--xlabel` (`-x`) and `--ylabel` (`-y`) from shell scripts. For custom plots, pass `axis_limits`, `xlabel` and `ylabel` to the Python function `cgcnn_test`. Use complete option names or listed aliases in commands. The parser rejects abbreviated long options.

## Python API

### 1. Importing the package

There are three main modules available in the package:

- `cgcnn2.data`: For loading and preprocessing the data.
- `cgcnn2.model`: Building blocks for the CGCNN model.
- `cgcnn2.utils`: Some utility functions.

```python
from cgcnn2.data import CIFData, collate_pool
from cgcnn2.model import CrystalGraphConvNet
from cgcnn2.utils import cgcnn_test
```

### 2. Data Preparation

To input material structures into CGCNN, you need to define a custom dataset. Before doing so, make sure you have the following files:

- `CIF` files recording the structures of the materials you wish to study.
- Target properties for each material (not needed for prediction jobs).

Organize these files in a directory (`root_dir`) with the following structure:

1. `id_prop.csv` (optional for prediction):
   A headerless CSV with a unique material ID and a numeric target on each row. IDs are filename stems, so `001` and `Si.1` refer to `001.cif` and `Si.1.cif`. Paths and duplicate IDs are rejected.
1. `atom_init.json`:
   A JSON file that provides the initialization vector for each element. For the bundled models, run `atom-gen` in your data directory to copy the packaged file.
1. `CIF` files:
   One `.cif` file per material, named `ID.cif`, where `ID` matches the entries in `id_prop.csv`.

Once your `root_dir` (for example, `examples/data/sample-regression`) contains these files, you can load the dataset using the `CIFData` class:

```python
dataset = CIFData("examples/data/sample-regression")
```

This will prepare your crystal structures (and, if provided, their target properties) for use with CGCNN. Then, we can build a `torch.utils.data.DataLoader` object that can be used to load the dataset in a batch.

```python
from torch.utils.data import DataLoader

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_pool,
)
```

### 3. Model Loading

A checkpoint holds the model weights and the hyperparameters of the architecture, so the model is rebuilt from the checkpoint and the dataset, which provides the input feature lengths:

```python
import torch
from cgcnn2.pretrained_models import FORMATION_ENERGY_MODEL
from cgcnn2.utils import load_checkpoint, model_from_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = load_checkpoint(FORMATION_ENERGY_MODEL)
model = model_from_checkpoint(checkpoint, dataset).to(device)
```

Checkpoints contain only tensors and plain Python values, so they load with the default `weights_only=True`; only load checkpoint files from sources you trust.

### 4. Prediction

`cgcnn_test` writes the predictions to a CSV file and, when the dataset has an `id_prop.csv`, logs the MAE, MSE and R² and saves a parity plot:

```python
cgcnn_test(
    model, loader, device, results_file="results.csv", plot_file="parity_plot.png"
)
```

For downstream analysis in Python, `cgcnn_pred` loads the dataset and the model in one call and returns the predictions and the crystal descriptors (the atom features after the convolutions, averaged over each crystal) as NumPy arrays; it writes no files and computes no metrics:

```python
from cgcnn2.pretrained_models import FORMATION_ENERGY_MODEL
from cgcnn2.utils import cgcnn_pred

predictions, descriptors = cgcnn_pred(
    FORMATION_ENERGY_MODEL, "examples/data/sample-regression"
)
```

Both arrays follow the order of `id_prop.csv`, or the sorted IDs of the CIF files when there is none.

### Reuse graphs across models

Pass the same `CIFData` object to multiple models to build each graph once. Keep the default `num_workers=0` to share the cache in the current process.

```python
from cgcnn2.data import CIFData
from cgcnn2.pretrained_models import BAND_GAP_MODEL, FORMATION_ENERGY_MODEL
from cgcnn2.utils import cgcnn_pred

data = CIFData("examples/data/sample-regression")
energy, _ = cgcnn_pred(FORMATION_ENERGY_MODEL, data)
gap, _ = cgcnn_pred(BAND_GAP_MODEL, data)
```

For structures already in memory, use `CIFData(structure)` or `CIFData(structures)`. Each pymatgen `Structure` must be nonempty with fully ordered sites. The dataset uses the bundled atom features, preserves sequence order and assigns positional IDs and NaN targets. Create a new dataset after changing any input. Use `cache_size=0` to disable caching or set a positive limit for large datasets.

Use the same input representation, site order, device and batch size when comparing results. A CIF round trip can change coordinates or the order of equidistant sites, including which neighbors fill the last slot. Different batch sizes and devices can also produce small floating-point differences.

To reuse graphs in a later session, save a snapshot and pass the loaded list to `cgcnn_pred`. Only load trusted snapshots. `cgcnn_pred` checks the CPU tensors, graph dimensions and local neighbor indices before batching. The list does not identify the atom feature table or cutoff. Rebuild it whenever structures, atom features or graph settings change.

```python
import torch

torch.save(list(data), "graphs.pt")
graphs = torch.load("graphs.pt", weights_only=True, map_location="cpu", mmap=True)
energy, _ = cgcnn_pred(FORMATION_ENERGY_MODEL, graphs)
```

Graph construction uses pymatgen on the CPU. With CUDA-enabled PyTorch, pass `device="cuda"` to `cgcnn_pred` to run the model on the GPU. Shared graphs stay in CPU memory and can be reused on either device.

## Training options

Use `--full-set` for a reproducible split with a fixed seed of 0. Training receives 60% and validation 20% by default. The test set receives the remainder. Adjust `--train-ratio` and `--valid-ratio` to leave at least one structure in each set. Older scripts can supply `--test-ratio` as a consistency check. Alternatively, pass `--train-set`, `--valid-set` and `--test-set` together.

| Option                         | Effect                                                                                                                                                                                       |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `-e`, `--epochs`               | Train for up to 1,000 epochs by default. The original `--epoch` spelling still works.                                                                                                        |
| `-b`, `--batch-size`           | Process 256 crystals per batch by default. Reduce this value if device memory is limited. Batch normalization requires at least two atoms per training batch, including the final batch.     |
| `--device`                     | Choose a PyTorch device such as `cpu`, `cuda`, `cuda:1` or `mps`. The default is CUDA when available and CPU otherwise.                                                                      |
| `-j`, `--workers`              | Use 0 workers by default so cached graphs remain available in the main process.                                                                                                              |
| `--random-seed`                | Seed weight initialization and batch order. The default is 42.                                                                                                                               |
| `--lr`, `--learning-rate`      | Set the Adam learning rate for `cgcnn-tr`. The default is 0.01.                                                                                                                              |
| `--lr-fc`, `--lr-non-fc`       | For `cgcnn-ft`, use 0.01 for selected fully connected layers and 0.001 for the other layers by default.                                                                                      |
| `--stop-patience`              | Stop after the specified number of epochs without an improvement in validation MAE. Disabled by default.                                                                                     |
| `--lr-patience`, `--lr-factor` | Positive patience enables [ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html). The learning rate multiplier defaults to 0.5. |

During fine-tuning, `--train-last-fc` applies `--lr-fc` and any requested `--reset` only to the output layer. The remaining layers still train at `--lr-non-fc`.

### Targets and checkpoints

Training and validation require finite targets. The training targets must vary. The model minimizes the mean squared error of targets standardized using the training mean and standard deviation. After each epoch, the validation MAE determines whether to save the checkpoint. The output layer of the saved model incorporates the target statistics so that predictions are in the original units.

### Specialized training

- `--train-force-set` adds all structures in another directory to the training portion of `--full-set`. The directories must have distinct IDs.
- A positive `--bias-temperature` weights both the training loss and validation errors by `exp(-target / bias_temperature)`. This favors structures with low targets such as low energies. Checkpoint selection then uses the weighted MAE.
