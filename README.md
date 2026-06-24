# Hessian-Based Structured Pruning

This repository provides a simple post-training Hessian pruning implementation for the wavelength-encoded optical classifier described in the accompanying manuscript.

The script computes a second-order importance score for each fully connected weight:

```text
s_q = 0.5 * H_qq * w_q^2
```

Scores belonging to the same input feature are summed across all output classes. Feature dimensions with the lowest aggregated importance are removed together with the corresponding columns of the classifier weight matrix.

## Supported datasets

The script processes:

- MNIST
- FSDD
- CIFAR-10

## Requirements

- Python 3
- NumPy
- SciPy

Install the dependencies with:

```bash
pip install numpy scipy
```

## Input structure

Arrange the input files as follows:

```text
MNIST/
|-- classifier_fc_params.mat
`-- features_512_mat/
    |-- feature_1_T2_P2.mat
    |-- feature_2_T5_P5.mat
    `-- ...

FSDD/
|-- classifier_fc_params.mat
`-- features_512_mat/
    `-- ...

CIFAR-10/
|-- classifier_fc_params.mat
`-- features_512_mat/
    `-- ...
```

Input requirements:

- `classifier_fc_params.mat` must contain `fc_weight` with shape `(num_classes, 512)`.
- Each feature file must contain `tensor`, normally with shape `(1, 512)`.
- Feature file names must follow `feature_<index>_T<true_label>_P<predicted_label>.mat`.

## Usage

Set the desired pruning fraction in `HessianPruning.py`:

```python
pruning_percentage = 0.6
```

This example removes 60% of the feature dimensions and retains 40%.

Run:

```bash
python HessianPruning.py
```

## Output

For each dataset, the script creates:

```text
<dataset>/pruning_results<pruning_percentage>.mat
```

The output includes the original data, pruned features and weights, retained and removed indices, feature importance, and classification accuracy before and after pruning.

For backward I/O compatibility, the output field `hessian_matrix` stores a diagonal matrix of aggregated Hessian-based feature importance rather than the full parameter Hessian.
