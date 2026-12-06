"""
binary2seq.py - turns a program into byte sequences for the RNN (book Section 6.3.2).

How it works (book Code 6.2):
    1. Read the program as raw bytes (numbers 0 to 255).
    2. Cut the bytes into chunks of config.sequence_length (50) bytes each.
    3. Pad the last chunk with the value 256. Real bytes only go up to 255, so
       256 can never be confused with real data. It works as a "nothing here" token.
    Result: a 2D array with one row per chunk, shape (number_of_chunks, 50).

CHANGED from the original:
    * The original saved every program as a big text file of numbers
      (data/Seq-ori/...txt) and re-read those files every epoch, which is very
      slow. Now get_sequence() converts a program on the fly straight from
      data/binary/, which only takes milliseconds.
    * The original built its file list from data/CFG_hex/ (the GNN's
      preprocessing output). That dependency is gone.
    * Only the first config.max_size bytes are used, so one huge program cannot
      run the GPU out of memory.

Try it on one file:
    python binary2seq.py data/binary/Virus/<some file>
"""
import sys
import numpy as np
import config


def get_sequence(filename):
    """Return the program's bytes as an int32 array of shape (chunks, sequence_length)."""
    data = np.fromfile(filename, dtype=np.uint8)[:config.max_size]
    seq_len = config.sequence_length
    # Round the length up to the next multiple of seq_len, e.g. 120 bytes -> 150.
    num_chunks = int(np.ceil(len(data) / seq_len))
    # Start with every slot set to the padding value (256), then copy the real bytes in.
    padded = np.full(num_chunks * seq_len, config.max_features - 1, dtype=np.int32)
    padded[:len(data)] = data
    return padded.reshape(num_chunks, seq_len)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python binary2seq.py <path to a program file>')
    else:
        seq = get_sequence(sys.argv[1])
        print('Shape:', seq.shape, '(chunks, bytes per chunk)')
        print('First chunk:', seq[0])
        print('Last chunk (note the 256 padding):', seq[-1])
