"""
binary2cfg.py - extracts a control flow graph (CFG) from every program (book Section 6.3.3).

A CFG describes how a program can move through its code:
    * each NODE is a basic block: a run of instructions with no jumps in the
      middle (control enters at the top and leaves at the bottom)
    * each EDGE is a possible jump from one block to another
      (if/else branches, loops, function calls, returns)
Each node's features are the raw bytes of its block (0-255), padded with the
value 257 up to config.feature_dim (345) bytes.

IMPORTANT CHANGE (the main reason this file was rewritten):
    The original loaded every program as a raw "blob" of i386 code and started
    disassembling at byte 0. Byte 0 of a Windows .exe is the file header ("MZ..."),
    not code, so angr stopped after about 12 bytes. We tested 10 files: EVERY file,
    benign or malware, became the same 1-node graph covering 0.00% to 0.03% of the
    program. Here angr reads the file as a real Windows program (PE format), starts
    at the true entry point, and uses CFGFast (static analysis) instead of
    CFGEmulated (slow symbolic execution). The same 10 files then gave graphs of
    400 to 26,000 nodes covering 1% to 74% of each program.

Other changes:
    * Reads the program list from data/binary/ (our balanced dataset).
    * Runs 3 files at once in separate processes, with a time limit per file.
      (The original used threads, which only use one CPU core in Python.)
    * Saves each graph as data/CFG/<Benign or Virus>/<hash>.npz holding two
      arrays: "features" (nodes x 345) and "edges" (pairs of node numbers).
      The original's JSON output went to data2/ while the next step read data/,
      so the two steps never connected.
    * Blocks longer than feature_dim bytes are cut to feature_dim. (The original
      would crash on them later, because rows of different lengths cannot be stacked.)
    * Writes data/cfg_status.csv with the time, size, and success of each file.

This needs the separate angr environment (angr does not need TensorFlow):
    ~/cs440/venv-angr/bin/python binary2cfg.py
"""
import glob
import logging
import multiprocessing as mp
import os
import time
import numpy as np
import config
# Importing angr takes several seconds. Doing it once here means every worker
# process (which starts as a copy of this one) already has it loaded.
import angr

WORKERS = 3         # programs analyzed at the same time (each one uses a lot of memory)
TIME_LIMIT = 300     # seconds allowed per program before we give up on it
OUT_DIR = 'data/CFG'


def output_path(binary_path):
    """data/binary/Virus/abc123 -> data/CFG/Virus/abc123.npz"""
    folder = os.path.basename(os.path.dirname(binary_path))
    return os.path.join(OUT_DIR, folder, os.path.basename(binary_path) + '.npz')


def extract_CFG(binary_path):
    """Build the CFG of one program with angr and save it as an .npz file."""
    # angr prints a lot of warnings about unusual code; hide them.
    for name in ['angr', 'cle', 'pyvex', 'claripy']:
        logging.getLogger(name).setLevel(logging.CRITICAL)

    # Let angr detect the file format (Windows PE) and find the real entry point.
    # auto_load_libs=False: do not try to load Windows DLLs, just this program.
    proj = angr.Project(binary_path, load_options={'auto_load_libs': False})
    cfg = proj.analyses.CFGFast(normalize=True)

    # Give every block (node) a number 0, 1, 2, ...
    node_ids = {}
    features = []
    for node in cfg.graph.nodes():
        node_ids[node] = len(node_ids)
        block_bytes = node.byte_string or b''   # empty for hooked/imported functions
        values = list(block_bytes[:config.feature_dim])
        values += [config.max_features] * (config.feature_dim - len(values))
        features.append(values)

    edges = [[node_ids[a], node_ids[b]] for a, b in cfg.graph.edges()]
    features = np.array(features, dtype=np.uint16).reshape(-1, config.feature_dim)
    edges = np.array(edges, dtype=np.int32).reshape(-1, 2)

    out = output_path(binary_path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, features=features, edges=edges)


def Graphdata():
    files = sorted(glob.glob('data/binary/Benign/*') + glob.glob('data/binary/Virus/*'))
    todo = [f for f in files if not os.path.exists(output_path(f))]
    print('%d programs, %d already done, %d to analyze' % (len(files), len(files) - len(todo), len(todo)))

    # Record what happens to each file in data/cfg_status.csv as we go
    # (appends, so restarting the script keeps the earlier lines).
    if not os.path.exists('data/cfg_status.csv'):
        with open('data/cfg_status.csv', 'w') as status_file:
            status_file.write('hash,folder,result,seconds\n')
    running = {}   # process -> (file, start time)
    done = 0
    while todo or running:
        # Start new workers until WORKERS are running.
        while todo and len(running) < WORKERS:
            f = todo.pop(0)
            p = mp.Process(target=extract_CFG, args=(f,))
            p.start()
            running[p] = (f, time.time())
        # Check on the running workers.
        for p in list(running):
            f, start = running[p]
            elapsed = time.time() - start
            if not p.is_alive() or elapsed > TIME_LIMIT:
                if p.is_alive():
                    p.terminate()          # took too long, give up on this file
                    result = 'timeout'
                elif os.path.exists(output_path(f)):
                    result = 'ok'
                else:
                    result = 'failed'
                p.join()
                del running[p]
                done += 1
                with open('data/cfg_status.csv', 'a') as status_file:
                    status_file.write('%s,%s,%s,%.1f\n' % (os.path.basename(f),
                                      os.path.basename(os.path.dirname(f)), result, elapsed))
                if done % 50 == 0:
                    print('%d analyzed, %d left' % (done, len(todo) + len(running)), flush=True)
        time.sleep(0.2)
    print('Done. Graphs are in %s/, status in data/cfg_status.csv' % OUT_DIR)


if __name__ == '__main__':
    Graphdata()
