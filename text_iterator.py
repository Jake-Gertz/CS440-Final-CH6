"""
text_iterator.py - feeds batches of byte sequences to the RNN during training.

Each batch holds several programs. Because programs have different lengths,
they turn into different numbers of 50-byte chunks. All chunks from all
programs in the batch are stacked into ONE big array, and a second array
("spans") records which rows belong to which program:

    program 1 -> rows 0 to 7,599      spans[0] = [0, 7600]
    program 2 -> rows 7,600 to 8,899  spans[1] = [7600, 8900]
    ...

The RNN reads every chunk, then adds up the rows of each program to get one
feature vector per program (see across_sum_layer in rnn.py).

CHANGED from the original:
    * Reads programs directly with binary2seq.get_sequence() instead of slow
      text files (np.loadtxt).
    * np.int was removed from NumPy (1.24+); replaced with int.
    * Uses tf.keras.utils.PyDataset, the current name for Keras's Sequence class.
    * The shuffle uses a fixed seed so runs can be repeated.
    * Batches are limited by total chunk count as well as program count (see
      rnn_max_chunks in config.py), so big programs cannot overflow the GPU.
"""
import os
import numpy as np
import tensorflow as tf
import config
from binary2seq import get_sequence


class text_iterator(tf.keras.utils.PyDataset):
    def __init__(self, filenames, labels, batch_size, shuffle=True):
        super().__init__()
        self.filenames = list(filenames)
        self.labels = list(labels)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(config.seed)
        self.order = np.arange(len(self.filenames))
        # How many 50-byte chunks each program will turn into. We can work
        # this out from the file size alone, without reading the file.
        self.num_chunks = [int(np.ceil(min(os.path.getsize(f), config.max_size) / config.sequence_length))
                           for f in self.filenames]
        self.on_epoch_end()

    def make_batches(self):
        """Group programs (in the current order) into batches. A batch is
        closed when it has batch_size programs or adding the next program
        would go over config.rnn_max_chunks chunks."""
        self.batches = []
        current, current_chunks = [], 0
        for i in self.order:
            too_many_programs = len(current) == self.batch_size
            too_many_chunks = current_chunks + self.num_chunks[i] > config.rnn_max_chunks
            if current and (too_many_programs or too_many_chunks):
                self.batches.append(current)
                current, current_chunks = [], 0
            current.append(i)
            current_chunks += self.num_chunks[i]
        if current:
            self.batches.append(current)

    def __len__(self):
        # Number of batches per epoch.
        return len(self.batches)

    def __getitem__(self, idx):
        batch_ids = self.batches[idx]
        chunks, spans, batch_y = [], [], []
        start = 0
        for i in batch_ids:
            seq = get_sequence(self.filenames[i])
            chunks.append(seq)
            spans.append([start, start + seq.shape[0]])
            start += seq.shape[0]
            batch_y.append(self.labels[i])
        x = np.concatenate(chunks, axis=0)
        return (x, np.array(spans, dtype=np.int32)), np.array(batch_y, dtype=np.int32)

    def on_epoch_end(self):
        # Keras calls this after every epoch. Shuffle the training order,
        # then regroup the programs into batches.
        if self.shuffle:
            self.rng.shuffle(self.order)
        self.make_batches()
