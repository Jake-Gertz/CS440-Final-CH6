"""
tf_utils.py - makes the train / validation / test split shared by all models.

Run it once from the code folder, after binary2image.py:
    python tf_utils.py cnn

It also holds GNNGraph, the small class graph_iterator.py uses for each graph.
"""
import glob
import os
import pickle
import struct
import numpy as np
from sklearn.model_selection import train_test_split
import config


def is_windows_program(binary_path):
    """NEW: True if the file is a normal 32-bit or 64-bit Windows program.

    A Windows program (PE file) starts with "MZ". The number stored at byte
    0x3C tells where the "PE\\0\\0" signature is, and right after it comes the
    CPU type: 0x014c = 32-bit x86, 0x8664 = 64-bit x86.

    DikeDataset's benign folder contains 21 files that fail this test:
    Windows Update patch files (they start with "DC", not programs at all),
    old DOS and 16-bit Windows 3.x programs, and one Itanium program.
    """
    with open(binary_path, 'rb') as f:
        header = f.read(4096)
    if header[:2] != b'MZ' or len(header) < 0x40:
        return False
    pe_offset = struct.unpack('<I', header[0x3c:0x40])[0]
    with open(binary_path, 'rb') as f:
        f.seek(pe_offset)
        pe_header = f.read(6)
    if len(pe_header) < 6 or pe_header[:4] != b'PE\x00\x00':
        return False
    machine = struct.unpack('<H', pe_header[4:6])[0]
    return machine in (0x014c, 0x8664)


def binary_for_image(image_path):
    """data/L/Virus/abc123_L.png -> data/binary/Virus/abc123"""
    folder = os.path.basename(os.path.dirname(image_path))
    return os.path.join('data', 'binary', folder, os.path.basename(image_path)[:-len('_L.png')])


def split_images():
    """NEW: train / validation / test split, shared by ALL models
    (CNN, ResNet, LSTM, and GNN all use exactly the same programs).

    Why this replaces the original split():
      * split() listed files from data/CFG_hex/, which only exists after the
        angr CFG step (GNN preprocessing). The other models do not need it.
      * split() saved list POSITIONS (0, 1, 2, ...). detection.py later had to
        re-list the image folder and hope the files came back in the same order.
        Here we save the actual file names, so there is nothing to line up.
      * split() made only train and test. The book uses 70% train,
        10% validation, 20% test, so we do the same (see config.py).

    "Stratified" means each split keeps the same benign/malware ratio as the
    full dataset. A fixed random seed makes the split the same every run.
    """
    benign = sorted(glob.glob(os.path.join(config.data_dir, 'Benign', '*.png')))
    malware = sorted(glob.glob(os.path.join(config.data_dir, 'Virus', '*.png')))
    files = benign + malware
    labels = [config.benign_label] * len(benign) + [config.malware_label] * len(malware)

    # First cut off the test set (20%).
    rest_files, test_files, rest_labels, test_labels = train_test_split(
        files, labels, test_size=config.test_fraction,
        stratify=labels, random_state=config.seed)
    # Then split what is left into train (70% of total) and validation (10% of total).
    val_share = config.val_fraction / (config.train_fraction + config.val_fraction)
    train_files, val_files, train_labels, val_labels = train_test_split(
        rest_files, rest_labels, test_size=val_share,
        stratify=rest_labels, random_state=config.seed)

    split_data = {
        'train': (train_files, train_labels),
        'val': (val_files, val_labels),
        'test': (test_files, test_labels),
    }

    # Remove files that are not real Windows programs (see is_windows_program).
    # This is done AFTER splitting, so every other file stays in the same
    # train/val/test group it would have been in anyway.
    removed = []
    for name, (fns, lbs) in split_data.items():
        keep = [is_windows_program(binary_for_image(f)) for f in fns]
        removed += [(name, f) for f, k in zip(fns, keep) if not k]
        split_data[name] = ([f for f, k in zip(fns, keep) if k], [y for y, k in zip(lbs, keep) if k])
    with open('data/excluded_files.csv', 'w') as out:
        out.write('split,file\n')
        out.write(''.join('%s,%s\n' % (name, f) for name, f in removed))
    print('Removed %d files that are not 32/64-bit Windows programs (list in data/excluded_files.csv)' % len(removed))
    # Print a table like the book's Table 6.1 (size, benign, malicious).
    print('Split        Size  Benign  Malicious')
    for name, (fns, lbs) in split_data.items():
        lbs = np.array(lbs)
        print('%-10s %6d  %6d  %9d' % (name, len(lbs), np.sum(lbs == config.benign_label),
                                       np.sum(lbs == config.malware_label)))
    with open(config.image_split_data, 'wb') as jf:
        pickle.dump(split_data, jf)
    print('Saved split to', config.image_split_data)


# One graph, in the form gnn_batching() in graph_iterator.py expects
# (original class, unchanged).
class GNNGraph(object):
    def __init__(self, g, label, node_features=None):
        self.num_nodes = g.number_of_nodes()
        self.label = label
        self.node_features = node_features
        self.degrees = list(dict(g.degree()).values())
        self.edges = list(g.edges)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'cnn':
        # "cnn" is kept from when only the image models used this split.
        split_images()
    else:
        print('Usage: python tf_utils.py cnn   (makes the train/val/test split for all models)')
