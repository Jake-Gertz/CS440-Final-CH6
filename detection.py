"""
detection.py - trains and evaluates the malware detection models (book Section 6.4).

Usage (run from the code folder after "source ~/cs440/env.sh"):
    python detection.py cnn       Model A: the repo's small CNN (images)
    python detection.py resnet    Model B: the book's ResNet-50 (images)
    python detection.py lstm      Model C: BiLSTM on byte sequences (also: gru, rnn)
    python detection.py gnn       Model D: DGCNN on control flow graphs
                                  (needs "python binary2cfg.py" first, run with
                                  the angr environment: ~/cs440/venv-angr/bin/python)

Options:
    --name NAME    save this run under its own name, so experiments do not
                   overwrite each other, e.g.  python detection.py cnn --name cnn_lr0001
                   (without --name, the run is saved under the model name)
    --eval-only    skip training and re-score the saved best weights of a run

Before training, these steps must have been run once:
    python make_balanced_dataset.py   (choose the programs)
    python binary2image.py            (programs -> images, used by the image models)
    python tf_utils.py cnn            (70/10/20 split, shared by ALL models)

Each run writes to results/<name>/:
    metrics.json         accuracy, recall, precision, F1 on train/val/test
    history.json / .png  accuracy and loss for every training epoch
    confusion.png        confusion matrix on the test set
    settings.json        a copy of every setting in config.py for this run
    test_predictions.csv every test program with its true label, the model's
                         malware score (0 to 1), and its prediction
    model_info.json      number of weights and scoring speed
    train_time.json      how long training took
The best weights are saved to models/<name>/best.weights.h5.
(compare_models.py then combines these files from all models.)
"""
import argparse
import json
import os
import pickle
import time
import numpy as np
import tensorflow as tf
import config
from cnn import CNN_MAL
from resnet import RESNET_MAL
from rnn import RNN_MAL
from gnn import GNN_MAL
from text_iterator import text_iterator
from graph_iterator import *

IMAGE_MODELS = ('cnn', 'resnet')
SEQUENCE_MODELS = ('lstm', 'gru', 'rnn')


# ===========================================================================
# DATA LOADING
# ===========================================================================

def load_split():
    """Read the train/val/test split made by "python tf_utils.py cnn".
    Returns {'train': (files, labels), 'val': (...), 'test': (...)}."""
    with open(config.image_split_data, 'rb') as jf:
        return pickle.load(jf)


def binary_path_for(image_path):
    """Map an image back to the program it came from, e.g.
    data/L/Virus/abc123_L.png -> data/binary/Virus/abc123
    This lets the sequence models use EXACTLY the same split as the image
    models, so all models are tested on the same programs."""
    folder = os.path.basename(os.path.dirname(image_path))
    name = os.path.basename(image_path)[:-len('_L.png')]
    return os.path.join('data', 'binary', folder, name)


def image_settings(name):
    """Image size and batch size for each image model.
    Model A uses the original 32x32 images and batch size from config.py.
    Model B (ResNet-50) needs bigger images and therefore a smaller batch."""
    if name == 'resnet':
        return config.resnet_img_size, config.resnet_batch_size
    return config.img_height, config.batch_size


def prepare_data_image(name):
    """Build TensorFlow datasets for the train, validation, and test splits.

    CHANGED from the original:
      * Reads the file names directly from the split file instead of matching
        list positions against the CFG step's file order.
      * Returns separate validation and test sets. The original used the test
        set as the validation set, so the test score was not truly unseen data.
      * Only the training set is shuffled. The original also shuffled the test
        set, which made evaluation compare predictions to the wrong labels.
      * Shuffles single images BEFORE batching (the original shuffled whole
        batches, so the same images always ended up in the same batch).
    """
    img_size, batch_size = image_settings(name)

    def _parsefunc(filename, label):
        # Read the PNG, convert pixel values from 0..255 to 0.0..1.0,
        # and resize to the square size the model expects.
        img_st = tf.io.read_file(filename)
        img_dec = tf.io.decode_png(img_st, channels=config.channel)
        img = tf.cast(img_dec, tf.float32) / 255.
        img = tf.image.resize(img, [img_size, img_size], method='bilinear')
        return img, label

    def convert_dataset(files, labels, shuffle):
        AUTOTUNE = tf.data.AUTOTUNE
        ds = tf.data.Dataset.from_tensor_slices((files, labels))
        ds = ds.map(_parsefunc, num_parallel_calls=AUTOTUNE)
        # cache() keeps the decoded, resized images in memory after the
        # first epoch, so the large PNGs are only decoded once.
        ds = ds.cache()
        if shuffle:
            ds = ds.shuffle(len(files), seed=config.seed, reshuffle_each_iteration=True)
        return ds.batch(batch_size).prefetch(AUTOTUNE)

    datasets = {}
    for split_name, (files, labels) in load_split().items():
        datasets[split_name] = convert_dataset(files, labels, shuffle=(split_name == 'train'))
        # An extra, UNshuffled copy of the training set, used only to
        # measure training-set metrics at the end (book Table 6.2 has them).
        if split_name == 'train':
            datasets['train_eval'] = convert_dataset(files, labels, shuffle=False)
    return datasets


def prepare_data_seq():
    """Batches of byte sequences for the RNN models (see text_iterator.py).

    CHANGED from the original prepare_data_txt(): uses the same split as the
    image models, reads programs directly instead of text files, and does not
    shuffle the validation and test sets."""
    datasets = {}
    for split_name, (files, labels) in load_split().items():
        programs = [binary_path_for(f) for f in files]
        datasets[split_name] = text_iterator(programs, labels, config.rnn_batch_size,
                                             shuffle=(split_name == 'train'))
        if split_name == 'train':
            datasets['train_eval'] = text_iterator(programs, labels, config.rnn_batch_size, shuffle=False)
    return datasets


def prepare_data(name):
    if name in IMAGE_MODELS:
        return prepare_data_image(name)
    return prepare_data_seq()


# ===========================================================================
# BUILDING MODELS
# ===========================================================================

def loss_function():
    # The models output raw scores (logits), so from_logits=True.
    return tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)


def compile_model(model, learning_rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss=loss_function(), metrics=['accuracy'])
    return model


def build_model(name):
    """Create and compile a model, then run one fake input through it.
    Keras creates a model's weights the first time it sees data, so the fake
    input lets us load saved weights right away."""
    if name == 'cnn':
        # CHANGED: learning rate now comes from config.cnn_learning_rate.
        model = compile_model(CNN_MAL(config.num_classes), config.cnn_learning_rate)
        model(tf.zeros([1, config.img_height, config.img_width, config.channel]))
    elif name == 'resnet':
        model = compile_model(RESNET_MAL(config.num_classes), config.resnet_learning_rate)
        model(tf.zeros([1, config.resnet_img_size, config.resnet_img_size, config.channel]))
    else:
        # CHANGED: the original compiled with metrics=['acc'] but then read
        # 'val_accuracy' from the history, which crashed with a KeyError.
        model = compile_model(RNN_MAL(config.num_classes, name), config.rnn_learning_rate)
        model((tf.zeros([1, config.sequence_length], tf.int32), tf.constant([[0, 1]])))
    return model


# ===========================================================================
# TRAINING AND EVALUATION (shared by the image and sequence models)
# ===========================================================================

def results_folder(run_name):
    path = os.path.join(config.results_path, run_name)
    os.makedirs(path, exist_ok=True)
    return path


def best_weights_path(run_name):
    return os.path.join(config.model_save_path, run_name, 'best.weights.h5')


def save_settings(name, run_name):
    """Save a copy of every setting in config.py, so you can always tell
    which settings produced which results."""
    settings = {'model': name}
    for key, value in vars(config).items():
        if not key.startswith('_') and isinstance(value, (int, float, str, list, bool)):
            settings[key] = value
    with open(os.path.join(results_folder(run_name), 'settings.json'), 'w') as f:
        json.dump(settings, f, indent=2)


def train_model(name, run_name):
    """Train one model and keep the weights from its best epoch.

    CHANGED from the original training loop:
      * The original ran model.fit(epochs=5) inside a loop of 50 (250 epochs
        in total) and only looked at the FIRST of every 5 epochs when deciding
        whether to save. Here every epoch is checked.
      * "Best" is measured on the validation set, not the test set.
      * Saves the training history so we can plot accuracy and loss curves.
    """
    datasets = prepare_data(name)
    model = build_model(name)
    os.makedirs(os.path.dirname(best_weights_path(run_name)), exist_ok=True)
    save_settings(name, run_name)
    start_time = time.time()

    # This callback saves the weights whenever validation accuracy improves.
    save_best = tf.keras.callbacks.ModelCheckpoint(
        best_weights_path(run_name), monitor='val_accuracy', mode='max',
        save_best_only=True, save_weights_only=True, verbose=1)

    if name == 'resnet':
        # Phase 1: ResNet-50 frozen, train only the new top layer.
        print('\n=== ResNet-50 phase 1: frozen base, training the new top layer ===')
        history = model.fit(datasets['train'], validation_data=datasets['val'],
                            epochs=config.resnet_epochs, callbacks=[save_best])
        all_history = history.history

        if config.resnet_finetune_epochs > 0:
            # Phase 2: fine-tuning. Unfreeze the last few ResNet layers and train
            # with a very small learning rate so they adjust only slightly.
            # The model must be compiled again for the change to take effect.
            print('\n=== ResNet-50 phase 2: fine-tuning the last %d layers ===' % config.resnet_finetune_layers)
            model.unfreeze_top_layers(config.resnet_finetune_layers)
            compile_model(model, config.resnet_finetune_learning_rate)
            total = config.resnet_epochs + config.resnet_finetune_epochs
            history = model.fit(datasets['train'], validation_data=datasets['val'],
                                initial_epoch=config.resnet_epochs, epochs=total,
                                callbacks=[save_best])
            for key in all_history:
                all_history[key] += history.history[key]
    else:
        epochs = config.epochs if name == 'cnn' else config.rnn_epochs
        history = model.fit(datasets['train'], validation_data=datasets['val'],
                            epochs=epochs, callbacks=[save_best])
        all_history = history.history

    save_history(run_name, all_history)
    save_train_time(run_name, time.time() - start_time)
    return datasets


def predict_dataset(model, dataset):
    """Run the model over a dataset and return (true labels, predicted labels,
    malware scores). The malware score is the softmax probability of class 1,
    a number from 0 to 1. The prediction is malware when it is above 0.5.

    CHANGED: the original called model.predict(ds) and then looped over the
    dataset a SECOND time to collect the labels. Because that dataset was
    shuffled, the two passes saw the data in different orders, so the
    predictions were compared to the wrong labels. Here we take each batch's
    inputs and labels together, so they always line up.
    """
    if isinstance(dataset, tf.data.Dataset):
        batches = dataset                                    # image models
    else:
        batches = (dataset[i] for i in range(len(dataset)))  # sequence models
    y_true, y_pred, y_score = [], [], []
    for inputs, labels in batches:
        logits = model(inputs, training=False)
        y_pred.append(np.argmax(np.asarray(logits), axis=1))
        y_score.append(tf.nn.softmax(logits).numpy()[:, 1])
        y_true.append(np.asarray(labels))
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_score)


def evaluate_model(name, run_name, datasets=None):
    """Load the best saved weights and report metrics on train, val, and test."""
    if datasets is None:
        datasets = prepare_data(name)
    model = build_model(name)
    model.load_weights(best_weights_path(run_name))
    print('Loaded best weights from', best_weights_path(run_name))

    results = {}
    for split_name, ds_key in [('train', 'train_eval'), ('val', 'val'), ('test', 'test')]:
        start_time = time.time()
        y_true, y_pred, y_score = predict_dataset(model, datasets[ds_key])
        seconds = time.time() - start_time
        print('\n%s set:' % split_name)
        results[split_name] = metrics(y_true, y_pred)
        if split_name == 'test':
            plot_confusion(run_name, results[split_name])
            # The test files are never shuffled, so they come out in split order.
            save_predictions(run_name, load_split()['test'][0], y_true, y_pred, y_score)
            if name == 'resnet' and config.resnet_finetune_epochs > 0:
                # So the weight count includes the layers that fine-tuning trained.
                # This does not change any prediction (already made above).
                model.unfreeze_top_layers(config.resnet_finetune_layers)
            save_model_info(run_name, model, seconds, len(y_true))

    print_table(run_name, results)
    with open(os.path.join(results_folder(run_name), 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return results


# ===========================================================================
# METRICS AND CHARTS
# ===========================================================================

def metrics(y_true, y_pred):
    """Count the four outcomes and compute the book's four metrics.

    CHANGED: the original printed only the raw counts, recall, and accuracy.
    The book's Table 6.2 also reports precision and F1, so we compute those too.
    "Positive" means malware (label 1).

        TP = malware correctly flagged       FN = malware missed
        TN = benign correctly passed         FP = benign wrongly flagged
        Accuracy  = (TP + TN) / all       fraction of all files labeled correctly
        Recall    = TP / (TP + FN)        fraction of malware that was caught
        Precision = TP / (TP + FP)        fraction of "malware" alerts that were right
        F1        = harmonic mean of precision and recall
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    accuracy = (tp + tn) / max(len(y_true), 1)
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    result = {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
              'accuracy': accuracy, 'recall': recall, 'precision': precision, 'f1': f1}
    print('  TP=%d TN=%d FP=%d FN=%d | Acc=%.2f%% Rec=%.2f%% Pre=%.2f%% F1=%.2f%%' % (
        tp, tn, fp, fn, 100 * accuracy, 100 * recall, 100 * precision, 100 * f1))
    return result


def print_table(run_name, results):
    """Print results in the same layout as the book's Table 6.2."""
    print('\n' + run_name + ' results (percent), same layout as book Table 6.2')
    print('%-6s %7s %7s %7s %7s' % ('Split', 'Acc', 'Rec', 'Pre', 'F1'))
    for split_name in ['train', 'val', 'test']:
        r = results[split_name]
        print('%-6s %7.2f %7.2f %7.2f %7.2f' % (split_name, 100 * r['accuracy'],
              100 * r['recall'], 100 * r['precision'], 100 * r['f1']))


def save_history(run_name, history):
    """Save the per-epoch accuracy/loss numbers and plot them."""
    import matplotlib
    matplotlib.use('Agg')  # draw to a file, no window needed
    import matplotlib.pyplot as plt
    history = {k: [float(v) for v in vals] for k, vals in history.items()}
    with open(os.path.join(results_folder(run_name), 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    epochs = range(1, len(history['loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, history['accuracy'], label='train')
    ax1.plot(epochs, history['val_accuracy'], label='validation')
    ax1.set_title(run_name + ' accuracy')
    ax1.set_xlabel('epoch')
    ax1.legend()
    ax2.plot(epochs, history['loss'], label='train')
    ax2.plot(epochs, history['val_loss'], label='validation')
    ax2.set_title(run_name + ' loss')
    ax2.set_xlabel('epoch')
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(results_folder(run_name), 'history.png'), dpi=150)
    plt.close(fig)


def save_train_time(run_name, seconds):
    """NEW: save how long training took, for the comparison table."""
    with open(os.path.join(results_folder(run_name), 'train_time.json'), 'w') as f:
        json.dump({'train_seconds': seconds}, f, indent=2)


def save_predictions(run_name, image_files, y_true, y_pred, y_score):
    """NEW: one row per test program, used by compare_models.py for the ROC
    curves and to see which programs each model got wrong. Programs are named
    by their hash (the file name), which is the same for every model."""
    assert len(image_files) == len(y_true)
    with open(os.path.join(results_folder(run_name), 'test_predictions.csv'), 'w') as f:
        f.write('program,folder,label,score,prediction\n')
        for path, label, score, pred in zip(image_files, y_true, y_score, y_pred):
            folder = os.path.basename(os.path.dirname(path))
            program = os.path.basename(path)[:-len('_L.png')]
            f.write('%s,%s,%d,%.6f,%d\n' % (program, folder, label, score, pred))


def save_model_info(run_name, model, test_seconds, test_count):
    """NEW: model size and scoring speed, for the comparison table.
    Scoring time covers loading each input from disk and running the model,
    measured over the whole test set and divided by the number of programs."""
    info = {'total_weights': int(model.count_params()),
            'trainable_weights': int(sum(np.prod(w.shape) for w in model.trainable_weights)),
            'test_programs': test_count,
            'test_seconds': test_seconds,
            'ms_per_program': 1000 * test_seconds / max(test_count, 1)}
    with open(os.path.join(results_folder(run_name), 'model_info.json'), 'w') as f:
        json.dump(info, f, indent=2)


def plot_confusion(run_name, r):
    """Draw a 2x2 confusion matrix for the test set."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matrix = np.array([[r['TN'], r['FP']], [r['FN'], r['TP']]])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap='Blues')
    for i in range(2):
        for j in range(2):
            # White text on dark cells, black text on light cells, so it stays readable.
            color = 'white' if matrix[i, j] > matrix.max() / 2 else 'black'
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=14, color=color)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['benign', 'malware'])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['benign', 'malware'])
    ax.set_xlabel('predicted')
    ax.set_ylabel('actual')
    ax.set_title(run_name + ' test set')
    fig.tight_layout()
    fig.savefig(os.path.join(results_folder(run_name), 'confusion.png'), dpi=150)
    plt.close(fig)


# ===========================================================================
# GNN (Model D): uses its own training loop from graph_iterator.py
# ===========================================================================

def graph_path_for(image_path):
    """data/L/Virus/abc123_L.png -> data/CFG/Virus/abc123.npz"""
    folder = os.path.basename(os.path.dirname(image_path))
    name = os.path.basename(image_path)[:-len('_L.png')]
    return os.path.join('data', 'CFG', folder, name + '.npz')


def prepare_data_graph():
    """Same train/val/test split as every other model, as lists of graph files.

    CHANGED: the original loaded one giant pickle of all graphs and split it by
    list position. Programs whose CFG could not be built (see
    data/cfg_status.csv) have no graph file and are left out here."""
    datasets = {}
    for split_name, (files, labels) in load_split().items():
        pairs = [(graph_path_for(f), y) for f, y in zip(files, labels)]
        kept = [(g, y) for g, y in pairs if os.path.exists(g)]
        if len(kept) < len(pairs):
            print('%s: %d of %d programs have no graph and are skipped' % (split_name, len(pairs) - len(kept), len(pairs)))
        datasets[split_name] = ([g for g, _ in kept], [y for _, y in kept])
    datasets['train_eval'] = datasets['train']
    return datasets


def build_gnn(datasets):
    """Create the GNN and run one small batch through it so its weights exist."""
    model = GNN_MAL(config.num_classes)
    files, labels = datasets['train']
    first_inputs, _ = next(iterate_batches(files[:2], labels[:2], shuffle=False))
    model(first_inputs)
    return model


def train_gnn(run_name):
    """Train the GNN and keep the weights with the best validation accuracy.

    CHANGED from the original: the original saved a checkpoint after EVERY
    epoch (not the best one) and used the test set as its validation set.
    It also printed metrics without saving any history."""
    datasets = prepare_data_graph()
    model = build_gnn(datasets)
    os.makedirs(os.path.dirname(best_weights_path(run_name)), exist_ok=True)
    save_settings('gnn', run_name)
    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
    best_val = -1.0
    start_time = time.time()
    for epoch in range(1, config.gnn_epochs + 1):
        loss, acc = gnn_train(model, *datasets['train'])
        y_true, y_pred, val_loss, _ = gnn_test(model, *datasets['val'])
        val_acc = float(np.mean(y_true == y_pred))
        for key, value in [('loss', loss), ('accuracy', acc), ('val_loss', val_loss), ('val_accuracy', val_acc)]:
            history[key].append(value)
        message = 'Epoch %d/%d - loss: %.4f - accuracy: %.4f - val_loss: %.4f - val_accuracy: %.4f' % (
            epoch, config.gnn_epochs, loss, acc, val_loss, val_acc)
        if val_acc > best_val:
            best_val = val_acc
            model.save_weights(best_weights_path(run_name))
            message += '  (best so far, saved)'
        print(message, flush=True)
    save_history(run_name, history)
    save_train_time(run_name, time.time() - start_time)
    return datasets


def evaluate_gnn(run_name, datasets=None):
    """Load the best GNN weights and report metrics on train, val, and test."""
    if datasets is None:
        datasets = prepare_data_graph()
    model = build_gnn(datasets)
    model.load_weights(best_weights_path(run_name))
    print('Loaded best weights from', best_weights_path(run_name))
    results = {}
    for split_name in ['train', 'val', 'test']:
        start_time = time.time()
        y_true, y_pred, _, y_score = gnn_test(model, *datasets[split_name])
        seconds = time.time() - start_time
        print('\n%s set:' % split_name)
        results[split_name] = metrics(y_true, y_pred)
        if split_name == 'test':
            plot_confusion(run_name, results[split_name])
            # Graph files are named <hash>.npz. Rename them to the image name
            # format save_predictions expects, so every model reports the same names.
            image_names = [f[:-len('.npz')] + '_L.png' for f in datasets['test'][0]]
            save_predictions(run_name, image_names, y_true, y_pred, y_score)
            save_model_info(run_name, model, seconds, len(y_true))
    print_table(run_name, results)
    with open(os.path.join(results_folder(run_name), 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == '__main__':
    # CHANGED: the original always trained cnn, rnn, and gnn in a row.
    # Now you choose one model (and optionally a run name) on the command line.
    parser = argparse.ArgumentParser(description='Train and evaluate a malware detection model.')
    parser.add_argument('model', choices=list(IMAGE_MODELS) + list(SEQUENCE_MODELS) + ['gnn'])
    parser.add_argument('--name', default=None,
                        help='name for this run (default: the model name)')
    parser.add_argument('--eval-only', action='store_true',
                        help='skip training and evaluate the saved best weights')
    args = parser.parse_args()
    run_name = args.name or args.model

    # Same random seed every run, so results can be reproduced.
    tf.keras.utils.set_random_seed(config.seed)
    # Let TensorFlow use GPU memory as needed instead of grabbing all 8 GB at once.
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)

    if args.model == 'gnn':
        datasets = None
        if not args.eval_only:
            datasets = train_gnn(run_name)
        evaluate_gnn(run_name, datasets)
    else:
        datasets = None
        if not args.eval_only:
            datasets = train_model(args.model, run_name)
        evaluate_model(args.model, run_name, datasets)
