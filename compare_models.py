"""
compare_models.py - NEW: puts the results of all the models side by side.

Run this after every model has been trained and evaluated with detection.py
(each run must have results/<run>/test_predictions.csv, which detection.py
writes during evaluation; use "python detection.py <model> --eval-only" to
create it for an older run without retraining).

Usage (from the code folder after "source ~/cs440/env.sh"):
    python compare_models.py                       compares cnn resnet lstm gnn_glorot
    python compare_models.py --runs cnn cnn_lr0001 compares any runs you name

Writes to results/comparison/:
    summary.md         all the comparison tables, ready to read or copy
    comparison.json    the same numbers in machine-readable form
    errors.csv         every test program that at least one model got wrong
    roc.png            ROC curves of all models (full view and zoomed in)
    size_errors.png    error rates by file size, benign and malware separately

What it measures:
    * Test metrics plus AUC (area under the ROC curve). AUC looks at the
      malware scores instead of just the final yes/no answer: 1.0 means every
      malware program scored higher than every benign one, 0.5 is guessing.
    * A 95% confidence range for each accuracy, and McNemar's test for each
      pair of models, which tells whether one model really beats another or
      the gap could just be luck on this particular test set.
    * Overfitting: train accuracy minus test accuracy, and the best epoch.
    * Cost: number of weights, training time, preprocessing time per program,
      and scoring time per program.
    * Missed-file analysis: which programs each model got wrong, whether the
      models make the SAME mistakes, and whether mistakes depend on file size
      (our dataset's benign programs are much smaller than its malware).
"""
import argparse
import csv
import io
import json
import os
import random
import time
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve
import config

# Friendly names for the paper. Runs not listed here use their run name.
DISPLAY_NAMES = {'cnn': 'CNN (32x32)', 'resnet': 'ResNet-50', 'lstm': 'BiLSTM',
                 'gnn': 'DGCNN, lr 0.03', 'gnn_lr0001': 'DGCNN, lr 0.001',
                 'gnn_glorot': 'DGCNN, Glorot init'}
INPUT_TYPE = {'cnn': 'image', 'resnet': 'image', 'lstm': 'sequence', 'gru': 'sequence',
              'rnn': 'sequence', 'gnn': 'graph'}
# Line colors (checked for colorblind separation) and dash styles, so lines
# can be told apart even in black and white print.
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
DASHES = ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1))]
# Size groups for the file size analysis.
SIZE_BUCKETS = [('< 100 KB', 0, 100 * 1024), ('100 KB - 1 MB', 100 * 1024, 1024 * 1024),
                ('> 1 MB', 1024 * 1024, float('inf'))]
# Published test results from the book's Table 6.2 (percent).
BOOK = {'CNN': (97.48, 98.57, 99.36, 98.47), 'LSTM': (98.92, 98.09, 99.71, 98.90),
        'GNN': (96.93, 94.42, 99.90, 96.70)}

OUT = os.path.join(config.results_path, 'comparison')


# ===========================================================================
# LOADING EACH RUN'S RESULTS
# ===========================================================================

def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def model_type(run, settings):
    """The model behind a run (a run named cnn_lr0001 is still a cnn)."""
    if settings and 'model' in settings:
        return settings['model']
    return run


def load_run(run):
    folder = os.path.join(config.results_path, run)
    pred_path = os.path.join(folder, 'test_predictions.csv')
    if not os.path.exists(pred_path):
        raise SystemExit('%s is missing. Run "python detection.py <model> --name %s --eval-only" first.'
                         % (pred_path, run))
    settings = read_json(os.path.join(folder, 'settings.json'))
    r = {'run': run, 'name': DISPLAY_NAMES.get(run, run), 'model': model_type(run, settings),
         'metrics': read_json(os.path.join(folder, 'metrics.json')),
         'history': read_json(os.path.join(folder, 'history.json')),
         'info': read_json(os.path.join(folder, 'model_info.json')) or {}}

    # Training time: newer runs save it in train_time.json. For older runs we
    # use the time between settings.json (written just before training) and
    # history.json (written just after).
    train_time = read_json(os.path.join(folder, 'train_time.json'))
    if train_time:
        r['train_seconds'] = train_time['train_seconds']
    elif os.path.exists(os.path.join(folder, 'history.json')):
        r['train_seconds'] = (os.path.getmtime(os.path.join(folder, 'history.json'))
                              - os.path.getmtime(os.path.join(folder, 'settings.json')))
    else:
        r['train_seconds'] = None

    with open(pred_path) as f:
        rows = list(csv.DictReader(f))
    r['predictions'] = {row['program']: {'folder': row['folder'], 'label': int(row['label']),
                                         'score': float(row['score']), 'prediction': int(row['prediction'])}
                        for row in rows}
    return r


def file_size(program, folder):
    return os.path.getsize(os.path.join('data', 'binary', folder, program))


# ===========================================================================
# STATISTICS
# ===========================================================================

def wilson_interval(correct, total, z=1.96):
    """95% confidence range for an accuracy (Wilson score interval).
    With 390 test programs, an accuracy is only known to within about +/- 1 to 2 points."""
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return center - half, center + half


def mcnemar(a_right, b_right):
    """McNemar's exact test for two models scored on the same programs.
    Only the programs where the models DISAGREE matter: if A is right and B
    wrong on 10 of them, and the reverse on 2, is that a real difference?
    A p-value below 0.05 is usually called a significant difference."""
    a_only = int(np.sum(a_right & ~b_right))
    b_only = int(np.sum(~a_right & b_right))
    if a_only + b_only == 0:
        return a_only, b_only, 1.0
    return a_only, b_only, binomtest(a_only, a_only + b_only, 0.5).pvalue


def confusion(labels, preds):
    tp = int(np.sum((labels == 1) & (preds == 1)))
    tn = int(np.sum((labels == 0) & (preds == 0)))
    fp = int(np.sum((labels == 0) & (preds == 1)))
    fn = int(np.sum((labels == 1) & (preds == 0)))
    acc = (tp + tn) / len(labels)
    rec = tp / max(tp + fn, 1)
    pre = tp / max(tp + fp, 1)
    f1 = 2 * pre * rec / max(pre + rec, 1e-12)
    return {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn, 'accuracy': acc, 'recall': rec, 'precision': pre, 'f1': f1}


# ===========================================================================
# PREPROCESSING TIME
# ===========================================================================

def time_preprocessing(programs, sample_size=50):
    """Average time to turn one program into each model's input, measured on a
    random sample of test programs. This is a one-time cost per program that
    a real scanner would pay before the model even runs."""
    from PIL import Image
    from binary2image import getBinaryData, get_size
    from binary2seq import get_sequence
    rng = random.Random(config.seed)
    sample = rng.sample(programs, min(sample_size, len(programs)))
    paths = [os.path.join('data', 'binary', folder, p) for p, folder in sample]

    # Image: read bytes, lay them out as rows, encode as PNG (in memory only,
    # the same steps as binary2image.py).
    start = time.time()
    for path in paths:
        data = getBinaryData(path)
        width, height = get_size(len(data), None)
        pixels = np.zeros(width * height, dtype=np.uint8)
        pixels[:len(data)] = data
        Image.fromarray(pixels.reshape(height, width), mode='L').save(io.BytesIO(), format='PNG')
    image_ms = 1000 * (time.time() - start) / len(paths)

    # Sequence: read bytes and cut them into 50-byte chunks.
    start = time.time()
    for path in paths:
        get_sequence(path)
    seq_ms = 1000 * (time.time() - start) / len(paths)

    # Graph: angr CFG extraction times were recorded during binary2cfg.py.
    cfg_seconds = {}
    with open('data/cfg_status.csv') as f:
        for row in csv.DictReader(f):
            if row['result'] == 'ok':
                cfg_seconds[row['hash']] = float(row['seconds'])
    graph = [cfg_seconds[p] for p, _ in programs if p in cfg_seconds]
    return {'image': {'ms_per_program': image_ms, 'note': 'measured on %d test programs' % len(paths)},
            'sequence': {'ms_per_program': seq_ms, 'note': 'measured on %d test programs' % len(paths)},
            'graph': {'ms_per_program': 1000 * float(np.mean(graph)),
                      'median_ms': 1000 * float(np.median(graph)),
                      'max_ms': 1000 * float(np.max(graph)),
                      'note': 'angr CFGFast, from data/cfg_status.csv, %d test programs' % len(graph)}}


# ===========================================================================
# CHARTS
# ===========================================================================

def style_axes(ax):
    """Light, recessive grid and axes so the data lines stand out."""
    ax.grid(True, color='#e4e4e0', linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color('#9a9a94')
    ax.tick_params(colors='#55554f')


def plot_roc(runs, labels, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(10, 4.4))
    for i, r in enumerate(runs):
        fpr, tpr, _ = roc_curve(labels, r['scores'])
        for ax in (ax_full, ax_zoom):
            ax.plot(fpr, tpr, color=COLORS[i % len(COLORS)], linestyle=DASHES[i % len(DASHES)],
                    linewidth=2, label='%s (AUC %.4f)' % (r['name'], r['auc']))
    ax_full.plot([0, 1], [0, 1], color='#b5b5ae', linewidth=1, linestyle=':', label='random guessing')
    ax_full.set_xlim(0, 1)
    ax_full.set_ylim(0, 1.01)
    ax_full.set_title('ROC curves, test set')
    ax_zoom.set_xlim(0, 0.10)
    ax_zoom.set_ylim(0.80, 1.005)
    ax_zoom.set_title('Zoomed in: false positive rate 0 to 10%')
    for ax in (ax_full, ax_zoom):
        style_axes(ax)
        ax.set_xlabel('False positive rate (benign flagged as malware)')
        ax.set_ylabel('True positive rate (malware caught)')
    ax_full.legend(loc='lower right', fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_size_errors(size_table, run_names, out_path):
    """Grouped bars: error rate per size group, one bar per model.
    Left: benign programs wrongly flagged. Right: malware programs missed."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, cls, title in [(axes[0], 'benign', 'Benign programs wrongly flagged (false positives)'),
                           (axes[1], 'malware', 'Malware programs missed (false negatives)')]:
        groups = size_table[cls]
        x = np.arange(len(groups))
        width = 0.8 / len(run_names)
        for i, name in enumerate(run_names):
            rates = [100 * g['error_rate'][name] if g['count'] else 0 for g in groups]
            # A 2px white edge leaves a small gap between neighboring bars.
            ax.bar(x - 0.4 + width * (i + 0.5), rates, width, color=COLORS[i % len(COLORS)],
                   edgecolor='white', linewidth=2, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(['%s\n(n=%d)' % (g['bucket'], g['count']) for g in groups])
        ax.set_title(title, fontsize=10)
        style_axes(ax)
        ax.grid(False, axis='x')
    axes[0].set_ylabel('Error rate in this size group (%)')
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ===========================================================================
# MAIN
# ===========================================================================

def pct(x):
    return '%.2f' % (100 * x)


def fmt_time(seconds):
    if seconds is None:
        return 'n/a'
    if seconds < 120:
        return '%.0f s' % seconds
    if seconds < 7200:
        return '%.1f min' % (seconds / 60)
    return '%.2f h' % (seconds / 3600)


def main():
    parser = argparse.ArgumentParser(description='Compare the results of several runs.')
    # The first GNN run (learning rate 0.03, results/gnn/) answered "malware" for
    # every program, so it is left out by default: it would distort the
    # shared-mistakes and ensemble tables. Add it with --runs to see it anyway.
    parser.add_argument('--runs', nargs='+', default=['cnn', 'resnet', 'lstm', 'gnn_glorot'])
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    runs = [load_run(run) for run in args.runs]

    # Only compare programs that every run scored (they should all be the same 390).
    programs = sorted(set.intersection(*[set(r['predictions']) for r in runs]))
    for r in runs:
        if len(r['predictions']) != len(programs):
            print('Note: %s scored %d programs; comparing on the %d shared by all runs'
                  % (r['run'], len(r['predictions']), len(programs)))
    first = runs[0]['predictions']
    labels = np.array([first[p]['label'] for p in programs])
    folders = [first[p]['folder'] for p in programs]
    sizes = np.array([file_size(p, f) for p, f in zip(programs, folders)])
    for r in runs:
        r['scores'] = np.array([r['predictions'][p]['score'] for p in programs])
        r['preds'] = np.array([r['predictions'][p]['prediction'] for p in programs])
        r['right'] = r['preds'] == labels
        r['test'] = confusion(labels, r['preds'])
        r['auc'] = float(roc_auc_score(labels, r['scores']))
        r['ci'] = wilson_interval(int(np.sum(r['right'])), len(labels))
    names = [r['name'] for r in runs]
    lines = ['# Model comparison (test set: %d programs, %d benign / %d malware)\n'
             % (len(labels), np.sum(labels == 0), np.sum(labels == 1))]

    # --- Table 1: test metrics ----------------------------------------------
    lines.append('## 1. Test set results\n')
    lines.append('| Model | Input | Accuracy | 95% range | Recall | Precision | F1 | AUC | TP | TN | FP | FN |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in runs:
        t = r['test']
        lines.append('| %s | %s | %s | %s-%s | %s | %s | %s | %.4f | %d | %d | %d | %d |' % (
            r['name'], INPUT_TYPE.get(r['model'], '?'), pct(t['accuracy']), pct(r['ci'][0]), pct(r['ci'][1]),
            pct(t['recall']), pct(t['precision']), pct(t['f1']), r['auc'], t['TP'], t['TN'], t['FP'], t['FN']))
    lines.append('\nPositive = malware. FP = benign program flagged as malware (false alarm). '
                 'FN = malware missed.\n')

    lines.append('**Book Table 6.2, test set (different and 10x larger dataset):**\n')
    lines.append('| Book model | Accuracy | Recall | Precision | F1 |')
    lines.append('|---|---|---|---|---|')
    for model, vals in BOOK.items():
        lines.append('| %s | %.2f | %.2f | %.2f | %.2f |' % ((model,) + vals))
    lines.append('')

    # --- Table 2: overfitting ------------------------------------------------
    lines.append('## 2. Train vs. validation vs. test (overfitting check)\n')
    lines.append('| Model | Train acc | Val acc | Test acc | Train minus test | Best epoch / epochs run |')
    lines.append('|---|---|---|---|---|---|')
    for r in runs:
        m, h = r['metrics'], r['history']
        best = '%d / %d' % (int(np.argmax(h['val_accuracy'])) + 1, len(h['val_accuracy'])) if h else 'n/a'
        lines.append('| %s | %s | %s | %s | %+.2f | %s |' % (
            r['name'], pct(m['train']['accuracy']), pct(m['val']['accuracy']), pct(m['test']['accuracy']),
            100 * (m['train']['accuracy'] - m['test']['accuracy']), best))
    lines.append('')

    # --- Table 3: significance -------------------------------------------------
    lines.append('## 3. Is one model really better? (McNemar test, each pair)\n')
    lines.append('"A only" = programs A got right and B got wrong. p < 0.05 means the '
                 'difference is unlikely to be luck on this test set.\n')
    lines.append('| Model A | Model B | A only | B only | p-value | Significant? |')
    lines.append('|---|---|---|---|---|---|')
    pairs = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            a_only, b_only, p = mcnemar(runs[i]['right'], runs[j]['right'])
            pairs.append({'a': names[i], 'b': names[j], 'a_only': a_only, 'b_only': b_only, 'p': p})
            lines.append('| %s | %s | %d | %d | %.4f | %s |' % (names[i], names[j], a_only, b_only, p,
                                                                 'yes' if p < 0.05 else 'no'))
    lines.append('')

    # --- Table 4: cost -------------------------------------------------------
    print('Timing preprocessing steps...')
    prep = time_preprocessing(list(zip(programs, folders)))
    lines.append('## 4. Size and speed\n')
    lines.append('| Model | Weights (total) | Weights trained | Training time | Preprocessing per program | Scoring per program |')
    lines.append('|---|---|---|---|---|---|')
    for r in runs:
        info = r['info']
        p = prep[INPUT_TYPE.get(r['model'], 'image')]
        lines.append('| %s | %s | %s | %s | %.1f ms | %s |' % (
            r['name'], format(info['total_weights'], ',') if info else 'n/a',
            format(info['trainable_weights'], ',') if info else 'n/a', fmt_time(r['train_seconds']),
            p['ms_per_program'], '%.1f ms' % info['ms_per_program'] if info else 'n/a'))
    lines.append('\n- Preprocessing: image = read + make PNG; sequence = read + cut into 50-byte chunks; '
                 'graph = angr CFG extraction (median %.0f ms, slowest %.1f s).' % (
                     prep['graph']['median_ms'], prep['graph']['max_ms'] / 1000))
    lines.append('- Scoring = loading the prepared input from disk + running the model, '
                 'averaged over the test set, on the RTX 3060 Ti GPU.')
    lines.append('- "Weights trained" for ResNet-50 counts the weights unfrozen at the end of fine-tuning.\n')

    # --- Table 5: shared mistakes ----------------------------------------------
    lines.append('## 5. Do the models make the same mistakes?\n')
    wrong_count = np.sum([~r['right'] for r in runs], axis=0)
    lines.append('| Models wrong on the program | Programs |')
    lines.append('|---|---|')
    for k in range(len(runs) + 1):
        lines.append('| %d of %d | %d |' % (k, len(runs), int(np.sum(wrong_count == k))))
    lines.append('\nShared mistakes (programs both models got wrong; diagonal = each model\'s total mistakes):\n')
    lines.append('| | ' + ' | '.join(names) + ' |')
    lines.append('|---|' + '---|' * len(names))
    overlap = {}
    for a in runs:
        row = []
        for b in runs:
            shared = int(np.sum(~a['right'] & ~b['right']))
            overlap['%s|%s' % (a['name'], b['name'])] = shared
            row.append(str(shared))
        lines.append('| %s | %s |' % (a['name'], ' | '.join(row)))

    # Combining models: average the malware scores of all runs.
    avg_scores = np.mean([r['scores'] for r in runs], axis=0)
    ensemble = confusion(labels, (avg_scores > 0.5).astype(int))
    ensemble_auc = float(roc_auc_score(labels, avg_scores))
    any_right = float(np.mean(wrong_count < len(runs)))
    lines.append('\n- **Average of all models\' malware scores** (a simple ensemble): accuracy %s, '
                 'recall %s, precision %s, F1 %s, AUC %.4f (FP %d, FN %d).' % (
                     pct(ensemble['accuracy']), pct(ensemble['recall']), pct(ensemble['precision']),
                     pct(ensemble['f1']), ensemble_auc, ensemble['FP'], ensemble['FN']))
    lines.append('- **At least one model right:** %s%% of programs. This is the upper limit for any way '
                 'of combining these models.\n' % pct(any_right))

    hard = [i for i in np.argsort(-wrong_count) if wrong_count[i] >= max(2, len(runs) - 1)]
    if hard:
        lines.append('Programs that %d or more models got wrong:\n' % max(2, len(runs) - 1))
        lines.append('| Program (hash, first 12) | Actually | Size | ' + ' | '.join(names) + ' |')
        lines.append('|---|---|---|' + '---|' * len(names))
        for i in hard:
            cells = ['%.2f%s' % (r['scores'][i], '' if r['right'][i] else ' X') for r in runs]
            lines.append('| %s | %s | %d KB | %s |' % (programs[i][:12], 'malware' if labels[i] else 'benign',
                                                        sizes[i] // 1024, ' | '.join(cells)))
        lines.append('\nCells show each model\'s malware score (0 to 1, above 0.5 = flagged); X = wrong.\n')

    # --- Table 6: file size -----------------------------------------------------
    lines.append('## 6. Do mistakes depend on file size?\n')
    for cls, label_value in [('benign', 0), ('malware', 1)]:
        cls_sizes = sizes[labels == label_value]
        lines.append('- %s test programs: median size %d KB, %d%% under 100 KB.' % (
            cls.capitalize(), int(np.median(cls_sizes)) // 1024, round(100 * np.mean(cls_sizes < 100 * 1024))))
    for r in runs:
        fp_sizes = sizes[(labels == 0) & (r['preds'] == 1)]
        fn_sizes = sizes[(labels == 1) & (r['preds'] == 0)]
        lines.append('- %s: median size of false alarms %s, of missed malware %s.' % (
            r['name'], '%d KB' % (np.median(fp_sizes) // 1024) if len(fp_sizes) else 'none',
            '%d KB' % (np.median(fn_sizes) // 1024) if len(fn_sizes) else 'none'))
    lines.append('')
    size_table = {}
    for cls, label_value in [('benign', 0), ('malware', 1)]:
        size_table[cls] = []
        lines.append('**%s programs, error rate by size** (%s)\n' % (
            cls.capitalize(), 'false alarm rate' if cls == 'benign' else 'miss rate'))
        lines.append('| Size | Programs | ' + ' | '.join(names) + ' |')
        lines.append('|---|---|' + '---|' * len(names))
        for bucket, low, high in SIZE_BUCKETS:
            mask = (labels == label_value) & (sizes >= low) & (sizes < high)
            count = int(np.sum(mask))
            rates = {r['name']: float(np.mean(~r['right'][mask])) if count else 0.0 for r in runs}
            errors = {r['name']: int(np.sum(~r['right'][mask])) for r in runs}
            size_table[cls].append({'bucket': bucket, 'count': count, 'error_rate': rates, 'errors': errors})
            lines.append('| %s | %d | %s |' % (bucket, count, ' | '.join(
                '%s%% (%d)' % (pct(rates[n]), errors[n]) if count else '-' for n in names)))
        lines.append('')

    # --- Save everything -------------------------------------------------------
    plot_roc(runs, labels, os.path.join(OUT, 'roc.png'))
    plot_size_errors(size_table, names, os.path.join(OUT, 'size_errors.png'))
    lines.append('Charts: `roc.png` (ROC curves), `size_errors.png` (error rate by size). '
                 'Every wrongly classified program: `errors.csv`.')
    with open(os.path.join(OUT, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    with open(os.path.join(OUT, 'errors.csv'), 'w') as f:
        f.write('program,label,size_bytes,models_wrong,' + ','.join('%s_score' % r['run'] for r in runs) + '\n')
        for i in np.argsort(-wrong_count):
            if wrong_count[i] == 0:
                break
            f.write('%s,%s,%d,%d,%s\n' % (programs[i], 'malware' if labels[i] else 'benign', sizes[i],
                                          wrong_count[i], ','.join('%.4f' % r['scores'][i] for r in runs)))

    summary = {'test_programs': len(labels),
               'models': {r['name']: {'run': r['run'], 'test': r['test'], 'auc': r['auc'],
                                      'accuracy_95_range': r['ci'], 'train_seconds': r['train_seconds'],
                                      'info': r['info']} for r in runs},
               'mcnemar': pairs, 'shared_errors': overlap, 'preprocessing': prep,
               'ensemble_average': dict(ensemble, auc=ensemble_auc), 'at_least_one_right': any_right,
               'size_errors': size_table}
    with open(os.path.join(OUT, 'comparison.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('\n'.join(lines))
    print('\nSaved to', OUT)


if __name__ == '__main__':
    main()
