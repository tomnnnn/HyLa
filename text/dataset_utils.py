"""Dataset loader shared by the text-classification preprocessing scripts.

`remove_words.py` and `build_graph.py` need the documents together with the
split and label of every document.  The files under ``datasets/raw_data``
only provide part of that information (R8/R52 ship label + text, MR ships
labels, Ohsumed ships paths only), while the document text lives in
``datasets/corpus/<dataset>.txt`` in the same document order.

``load_dataset`` merges both sources and returns

    doc_content_list, splits, labels

with one entry per document.  ``splits`` contains ``"train"``/``"test"`` and
``labels`` contains the label names, so downstream code can rebuild the
label order from the training documents.
"""

import os

DATASETS = ('R8', 'R52', 'ohsumed', 'mr')

_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_DIR, 'datasets')


def _read_lines(path):
    """Read a file split on '\\n' only (MR text contains stray '\\r')."""
    with open(path, 'r', encoding='latin1') as f:
        text = f.read()
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    return [line.rstrip('\r') for line in lines]


def _corpus_text(dataset):
    return _read_lines(os.path.join(_DATA, 'corpus', dataset + '.txt'))


def _load_r8_r52(dataset):
    docs = _corpus_text(dataset)
    splits, labels = [], []
    for phase in ('train', 'test'):
        path = os.path.join(_DATA, 'raw_data', dataset, phase + '.txt')
        for line in _read_lines(path):
            label, sep, _text = line.partition('\t')
            if not sep:
                raise ValueError(f'malformed line in {path}: {line[:80]!r}')
            splits.append(phase)
            labels.append(label)
    return docs, splits, labels


def _load_ohsumed():
    docs = _corpus_text('ohsumed')
    splits, labels = [], []
    path = os.path.join(_DATA, 'raw_data', 'ohsumed.txt')
    for line in _read_lines(path):
        fields = line.split('\t')
        if len(fields) != 3:
            raise ValueError(f'malformed line in {path}: {line[:80]!r}')
        _doc_path, phase, label = fields
        splits.append('test' if phase == 'test' else 'train')
        labels.append(label)
    return docs, splits, labels


def _load_mr():
    docs = _corpus_text('mr')
    train = _read_lines(os.path.join(_DATA, 'raw_data', 'mr', 'label_train.txt'))
    test = _read_lines(os.path.join(_DATA, 'raw_data', 'mr', 'label_test.txt'))
    splits = ['train'] * len(train) + ['test'] * len(test)
    return docs, splits, train + test


def load_dataset(dataset):
    """Return ``(doc_content_list, splits, labels)`` for ``dataset``."""
    if dataset in ('R8', 'R52'):
        docs, splits, labels = _load_r8_r52(dataset)
    elif dataset == 'ohsumed':
        docs, splits, labels = _load_ohsumed()
    elif dataset == 'mr':
        docs, splits, labels = _load_mr()
    else:
        raise FileNotFoundError(f'dataset {dataset!r} is not supported by the local raw data')

    if not (len(docs) == len(splits) == len(labels)):
        raise ValueError(
            f'length mismatch for {dataset}: '
            f'{len(docs)} documents, {len(splits)} splits, {len(labels)} labels'
        )
    return docs, splits, labels
