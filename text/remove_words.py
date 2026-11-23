import sys 
sys.path.append("..") 
from nltk.corpus import stopwords
import nltk
from nltk.wsd import lesk
from nltk.corpus import wordnet as wn
from hype.hyla_utils import clean_str, loadWord2Vec
from dataset_utils import load_dataset
import argparse
import random
from collections import Counter

# nltk.download()
stop_words = set(stopwords.words('english'))
print(stop_words)

parser = argparse.ArgumentParser(description='Remove extra words')
parser.add_argument('--dataset', type=str, default='20ng',
                    choices=['20ng', 'R8', 'R52', 'ohsumed', 'mr'],
                    help='dataset name')
args = parser.parse_args()

dataset = args.dataset

# Raw documents in corpus order, with the split and label of each document
doc_content_list, splits, _ = load_dataset(dataset)

train_val_ids = [i for i, split in enumerate(splits) if split == 'train']
test_ids = [i for i, split in enumerate(splits) if split == 'test']

idx = list(range(len(train_val_ids)))
random.shuffle(idx)
train_val_ids = [train_val_ids[i] for i in idx]

idx = list(range(len(test_ids)))
random.shuffle(idx)
test_ids = [test_ids[i] for i in idx]

train_val_size = len(train_val_ids)
val_size = int(0.1 * train_val_size)
train_size = train_val_size - val_size
train_ids, val_ids = train_val_ids[:train_size], train_val_ids[train_size:]

# with open('datasets/data/ind.train.ids', "w") as f:
#     f.write('\n'.join([str(i) for i in train_ids]))
# with open('datasets/data/ind.val.ids', "w") as f:
#     f.write('\n'.join([str(i) for i in val_ids]))
# with open('datasets/data/ind.test.ids', "w") as f:
#     f.write('\n'.join([str(i) for i in test_ids]))

def get_clean_words(docs):
    clean_words = []
    for doc in docs:
        if args.dataset != "mr":
            temp = clean_str(doc).split()
            temp = list(filter(lambda x : x not in stop_words, temp))
        else:
            temp = clean_str(doc).split()
        clean_words.append(temp)
    return clean_words
clean_words = get_clean_words(doc_content_list)

word_freq = Counter()
# total = 0
for i in train_ids+test_ids+val_ids:
    doc_words = clean_words[i]
    word_freq.update(doc_words)

vocab, count = zip(*word_freq.most_common())
if dataset == "mr":
    cutoff = -1
else:
    cutoff = count.index(5)

vocab = set(vocab[:cutoff])

clean_docs = []
for words in clean_words:
    closed_words = [w for w in words if w in vocab ]
    doc_str = ' '.join(closed_words)
    clean_docs.append(doc_str)

clean_corpus_str = '\n'.join(clean_docs)

f = open('datasets/corpus/' + dataset + '.clean.txt', 'w')
f.write(clean_corpus_str)
f.close()

dataset = args.dataset
min_len = 10000
aver_len = 0
max_len = 0

f = open('datasets/corpus/' + dataset + '.clean.txt', 'r')
lines = f.readlines()
for line in lines:
    line = line.strip()
    temp = line.split()
    aver_len = aver_len + len(temp)
    if len(temp) < min_len:
        min_len = len(temp)
    if len(temp) > max_len:
        max_len = len(temp)
f.close()
aver_len = 1.0 * aver_len / len(lines)
print('min_len : ' + str(min_len))
print('max_len : ' + str(max_len))
print('average_len : ' + str(aver_len))
