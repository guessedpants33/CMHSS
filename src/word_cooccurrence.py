"""Count document-level word pairs using a sparse binary term matrix."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import triu
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

# Reconstructed stop-word additions for contractions and news boilerplate.
STOP = sorted(set(ENGLISH_STOP_WORDS) | {'ve', 're', 'll', 'don', 'didn', 'doesn',
    'isn', 'wasn', 'aren', 'weren', 'won', 'wouldn', 'couldn', 'shouldn', 'said', 'says', 'say', 'told', 'tell',
    'year', 'years', 'month', 'months', 'week', 'weeks', 'day', 'days', 'today', 'yesterday', 'tomorrow'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/dataset.csv')
    p.add_argument('--out_dir', default='results')
    p.add_argument('--min_df', type=int, default=25)
    p.add_argument('--max_df', type=float, default=0.4)
    p.add_argument('--top_k', type=int, default=30)
    args = p.parse_args()
    if args.top_k < 1:
        p.error('top_k must be positive')
    df = pd.read_csv(args.data).dropna(subset=['text'])
    vec = CountVectorizer(binary=True, min_df=args.min_df, max_df=args.max_df,
                          max_features=6000, stop_words=STOP, dtype=np.int64,
                          token_pattern=r"(?u)\b[a-z]{2,}\b")
    X = vec.fit_transform(df['text'].astype(str))
    pairs = triu(X.T @ X, k=1, format='coo')
    k = min(args.top_k, pairs.nnz)
    if k:
        ix = np.argpartition(-pairs.data, k-1)[:k]
        ix = ix[np.argsort(-pairs.data[ix], kind='stable')]
    else:
        ix = np.array([], dtype=int)
    terms = vec.get_feature_names_out()
    result = pd.DataFrame({'word1': terms[pairs.row[ix]], 'word2': terms[pairs.col[ix]],
                           'count': pairs.data[ix]})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / 'top30_word_pairs.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()

