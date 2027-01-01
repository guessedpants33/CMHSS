"""Find the five nearest TF-IDF neighbours of each article."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/dataset.csv')
    p.add_argument('--out_dir', default='results')
    p.add_argument('--top_k', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=128)
    args = p.parse_args()
    df = pd.read_csv(args.data).dropna(subset=['text', 'id']).reset_index(drop=True)
    if len(df) < 2 or args.top_k < 1 or args.batch_size < 1:
        p.error('At least two articles and positive top_k and batch_size are required.')
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                        sublinear_tf=True).fit_transform(df['text'].astype(str))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    k = min(args.top_k, len(df) - 1)
    ids, titles = df['id'].to_numpy(), df['title'].fillna('').to_numpy()
    # Batch computation avoids storing the full N x N dense similarity matrix.
    with (out / 'nearest_neighbors.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['i_id', 'i_title', 'j_id', 'j_title', 'cosine'])
        for start in range(0, len(df), args.batch_size):
            stop = min(start + args.batch_size, len(df))
            scores = cosine_similarity(X[start:stop], X)
            scores[np.arange(stop-start), np.arange(start, stop)] = -1
            for local, row in enumerate(scores):
                i = start + local
                indices = np.argpartition(-row, k-1)[:k]
                indices = indices[np.argsort(-row[indices], kind='stable')]
                for j in indices:
                    writer.writerow([ids[i], titles[i], ids[j], titles[j], float(row[j])])
    print(f'Saved nearest neighbours to {out}')


if __name__ == '__main__':
    main()

