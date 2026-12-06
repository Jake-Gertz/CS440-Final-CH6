"""
graph_iterator.py - loads graphs in batches and runs the GNN's training loop.

The GNN does not use Keras's model.fit(). Instead it has a hand-written loop:
for each batch of graphs, run the model, measure the loss, compute gradients
with tf.GradientTape, and update the weights.

CHANGED from the original:
    * Graphs are loaded from disk (data/CFG/...npz) one batch at a time. The
      original loaded every graph into memory at once, which would need about
      10 GB for our corrected (much larger) graphs.
    * gnn_train and gnn_test now also return the average loss and accuracy, so
      we can plot training curves like the other models.
    * gnn_test no longer shuffles (not needed, and keeps results repeatable).
    * Uses config.gnn_batch_size (the original used 500 graphs per batch).
"""
import math
import random
import networkx as nx
import numpy as np
import tensorflow as tf
import config
from tf_utils import GNNGraph


def load_graph(npz_path, label):
    """Read one saved CFG and turn it into the original GNNGraph object.
    Like the original code, edges are treated as undirected (nx.Graph)."""
    data = np.load(npz_path)
    features = data['features']
    g = nx.Graph()
    g.add_nodes_from(range(features.shape[0]))
    g.add_edges_from(data['edges'].tolist())
    return GNNGraph(g, label, features)


def gnn_batching(graph_batch):
    """Combine several graphs into one big graph (original code, unchanged)."""
    node_features = [g.node_features for g in graph_batch]
    node_features = np.concatenate(node_features, 0)
    g_num_nodes = [g.num_nodes for g in graph_batch]
    # graph_indexes[i] = [first node row, last node row + 1] of graph i
    graph_indexes = [[sum(g_num_nodes[0:i-1]), sum(g_num_nodes[0:i])] for i in range(1, len(g_num_nodes)+1)]
    batch_label = [g.label for g in graph_batch]
    total_node_degree = []
    indices = []
    for i, g in enumerate(graph_batch):
        total_node_degree.extend(g.degrees)
        start_pos = graph_indexes[i][0]
        for e in g.edges:
            node_from = start_pos + e[0]
            node_to = start_pos + e[1]
            indices.append([node_from, node_to])
            indices.append([node_to, node_from])
    total_node_num = len(total_node_degree)
    values = np.ones(len(indices), dtype=np.float32)
    indices = np.array(indices, dtype=np.int32).reshape(-1, 2)
    shape = np.array([total_node_num, total_node_num], dtype=np.int32)
    index_degree = [([i, i], 1.0/degree if degree >0 else 0) for i, degree in enumerate(total_node_degree)]
    index_degree = list(zip(*index_degree))
    return (indices, values, shape, node_features, batch_label,
            np.array(index_degree[0], dtype=np.int64), np.array(index_degree[1], dtype=np.float32), graph_indexes)


def iterate_batches(files, labels, shuffle):
    """Yield (model inputs, labels) for each batch of graphs."""
    order = list(range(len(files)))
    if shuffle:
        random.shuffle(order)
    for pos in range(math.ceil(len(order) / config.gnn_batch_size)):
        batch_ids = order[pos * config.gnn_batch_size: (pos + 1) * config.gnn_batch_size]
        batch_graphs = [load_graph(files[i], labels[i]) for i in batch_ids]
        indices, values, shape, features, batch_label, index_degree_0, index_degree_1, graph_indexes = gnn_batching(batch_graphs)
        # Keras only accepts arrays/tensors as model inputs, not Python lists.
        inputs = (indices, values, shape, features, index_degree_0, index_degree_1,
                  np.array(graph_indexes, dtype=np.int32))
        yield inputs, np.array(batch_label, dtype=np.int32)


def gnn_train(model, files, labels):
    """One epoch of training. Returns (average loss, accuracy)."""
    losses, correct, total = [], 0, 0
    for inputs, batch_label in iterate_batches(files, labels, shuffle=True):
        with tf.GradientTape() as tape:
            logits = model(inputs, training=True)
            loss = model.loss_fn(batch_label, logits)
        gradients = tape.gradient(loss, model.trainable_variables)
        model.opt.apply_gradients(zip(gradients, model.trainable_variables))
        losses.append(float(loss) * len(batch_label))
        correct += int(np.sum(np.argmax(logits.numpy(), -1) == batch_label))
        total += len(batch_label)
    return sum(losses) / total, correct / total


def gnn_test(model, files, labels):
    """Run the model without training.
    Returns (true labels, predictions, average loss, malware scores).
    CHANGED: also returns each graph's malware score (softmax probability of
    class 1), used for the ROC curve."""
    total_labels, total_predicts, total_scores, losses = [], [], [], []
    for inputs, batch_label in iterate_batches(files, labels, shuffle=False):
        logits = model(inputs, training=False)
        losses.append(float(model.loss_fn(batch_label, logits)) * len(batch_label))
        total_labels.extend(batch_label)
        total_predicts.extend(np.argmax(logits.numpy(), -1))
        total_scores.extend(tf.nn.softmax(logits).numpy()[:, 1])
    return (np.array(total_labels), np.array(total_predicts),
            sum(losses) / max(len(total_labels), 1), np.array(total_scores))
