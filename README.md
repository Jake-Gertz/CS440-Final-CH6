# AI Detection of PC Malware (CS 440 Final Project)

Code for our CS 440 final project, based on Chapter 6 of *AI for Cybersecurity: A Handbook of
Use Cases*. We repaired and extended the chapter's starter code, then trained and compared four
models that classify Windows programs as benign or malware without running them:

| Model | Input | Test accuracy |
|---|---|---|
| CNN | 32 x 32 grayscale image of the program | 95.64% |
| ResNet-50 (transfer learning) | 224 x 224 grayscale image | 98.46% |
| BiLSTM | raw bytes in 50-byte chunks | 97.44% |
| DGCNN (graph neural network) | control flow graph built with angr | 72.05% |

All four models use the same 70/10/20 split, and the scores are on the same 390 test programs.

## Data

The programs come from [DikeDataset](https://github.com/iosifache/DikeDataset), which is not
included here because it contains live malware. `make_balanced_dataset.py` expects it at
`~/cs440/DikeDataset`. Only read the files in an isolated Linux environment; nothing in this code
ever runs them.

## Setup

We ran everything in WSL (Ubuntu) with Python 3.12 and an NVIDIA GPU.

- Main environment: TensorFlow 2.21, plus numpy, pandas, scikit-learn, Pillow, matplotlib, scipy.
- Graph environment (only for `binary2cfg.py`): a separate venv with angr 10 and networkx.

## Running it

Run these from inside the `Code` folder, in order:

```bash
python make_balanced_dataset.py   # pick all 982 benign programs and 982 random malware
python binary2image.py            # turn each program into a grayscale image
python tf_utils.py cnn            # make the 70/10/20 split shared by all models
<angr venv>/bin/python binary2cfg.py   # build control flow graphs (graph model only, about 1 hour)

python detection.py cnn           # train and test each model
python detection.py resnet
python detection.py lstm
python detection.py gnn --name gnn_glorot

python compare_models.py          # tables, significance tests and figures used in the paper
```

Each run writes its scores to `results/<name>/` and its best weights to `models/<name>/`.

## Files (all in `Code/`)

| File | What it does |
|---|---|
| `config.py` | All settings (learning rate, batch size, epochs, file paths) |
| `make_balanced_dataset.py` | Builds the balanced benign/malware set from DikeDataset (new) |
| `binary2image.py` | Program bytes to grayscale image |
| `binary2seq.py` | Program bytes to 50-byte chunks for the BiLSTM |
| `binary2cfg.py` | Program to control flow graph with angr (rewritten) |
| `tf_utils.py` | Train/validation/test split and file checks |
| `cnn.py`, `resnet.py`, `rnn.py`, `gnn.py` | The four models (`resnet.py` is new) |
| `text_iterator.py`, `graph_iterator.py` | Feed byte sequences and graphs to the models in batches |
| `detection.py` | Trains and evaluates any model and saves its results |
| `compare_models.py` | Compares all models side by side (new) |

## Main changes from the book's code

- Windows programs for both classes (the book's benign files were Linux programs).
- A real validation set, a fixed seed, and best-epoch saving.
- Fixed an evaluation bug that compared predictions to the wrong labels.
- Removed a label leak in the sequence model.
- Real control flow graphs (the original settings made one-node graphs), trainable graph
  layer weights, a lower learning rate, and Glorot starting weights for the graph model.
- Added ResNet-50, which the book describes but does not include.

Each file's opening comment explains its changes in more detail.

## Authors

Tessa Downs, Amy Lee, Jake Dickinson. Boise State University, CS 440.
