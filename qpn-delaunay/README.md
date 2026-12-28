# Quantum Pointer Network for Delaunay Triangulation

Code for training and testing the models of our paper on the **Quantum Pointer Network (QPN)**, a hybrid
quantum-classical version of the Pointer Network (Ptr-Net) of [Vinyals et al. (2015)](https://arxiv.org/abs/1506.03134).
The QPN replaces the main classical components of the Ptr-Net with quantum neural networks (QNNs):

* **Quantum encoder and decoder:** an LSTM cell in which four QNNs compute the three gates and the candidate
  cell state.
* **Quantum attention:** `u_i^j = v^t tanh(Q_1(h_j^enc) + Q_2(h_i^dec))`, where the QNNs `Q_1` and `Q_2` replace
  the matrices `W_1` and `W_2`.

Each QNN has an encoding layer with trainable Bounded Angle Projection, `φ = π tanh(W_in x + b_in)`, a parameterized
circuit with data re-uploading, and a measurement layer followed by a linear layer. All circuits are simulated
exactly in PyTorch. A GPU or a quantum computer is not needed.

## Task

The input is a set of `n` points drawn uniformly from the unit square. The model outputs the Delaunay
triangulation as a sequence of point indices. We report two metrics:

* **Coverage:** the fraction of the correct triangles found by the model.
* **Accuracy:** the percentage of test instances with a completely correct triangulation.

## Installation

Python 3.9 or newer is needed.

```bash
pip install -r requirements.txt
```

## Usage

Open a notebook and run all cells. It first trains the models, then tests them, and finally shows the table and
the figure of the experiment.

| Notebook | Experiment | Training time (CPU) |
|---|---|---|
| [`01_main_n4.ipynb`](notebooks/01_main_n4.ipynb) | Main comparison, n = 4 | about 1.5 hours |
| [`02_main_n5.ipynb`](notebooks/02_main_n5.ipynb) | Main comparison, n = 5 | about 4 hours |
| [`03_parameter_sweep_n4.ipynb`](notebooks/03_parameter_sweep_n4.ipynb) | Number of parameters, n = 4 | about 2 hours |

You can also run the experiments from the command line:

```bash
python run.py n4                # train and test; or n5, sweep_n4
python run.py n4 --test         # test the trained models again
python run.py n4 --lr-search    # repeat the learning-rate search
```

The trained models and the figures of the notebooks are saved in `runs/`. Finished models are skipped, so an
interrupted experiment continues where it stopped.

The data and the models use fixed seeds, but small rounding differences between PyTorch versions and processors
grow during training. The result of a single run can therefore change by a few points.

## Structure

```
qpn/circuit.py     exact simulation of the quantum circuit
qpn/models.py      QNN, quantum LSTM cell, quantum attention, QPN and Ptr-Net
qpn/delaunay.py    data, target sequences, decoding mask and metrics
qpn/config.py      settings of the three experiments
qpn/train.py       training, test and learning-rate search
qpn/report.py      tables and figures
notebooks/         one notebook for each experiment
run.py             command-line version of the notebooks
```
