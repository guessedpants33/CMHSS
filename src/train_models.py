"""LDA topic modelling and binary TF-IDF framing classification."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def topic_model(df, args, out):
    # LDA uses counts, not TF-IDF weights.
    vec = CountVectorizer(stop_words='english', min_df=args.min_df, max_df=0.90)
    X = vec.fit_transform(df['text'])
    lda = LatentDirichletAllocation(n_components=args.n_topics, random_state=args.lda_seed,
                                    learning_method='batch', max_iter=10)
    weights = lda.fit_transform(X)
    terms = vec.get_feature_names_out()
    with (out / 'topics.txt').open('w', encoding='utf-8') as f:
        for i, component in enumerate(lda.components_):
            top = component.argsort()[-15:][::-1]
            f.write(f'Topic {i}: {", ".join(terms[top])}\n')
    cols = [f'topic_{i}' for i in range(args.n_topics)]
    yearly = pd.DataFrame(weights, columns=cols).assign(year=df['year'].to_numpy())
    yearly = yearly.groupby('year')[cols].mean().sort_index()
    yearly.to_csv(out / 'topic_prevalence_by_year.csv')
    selected = yearly.var().nlargest(min(5, args.n_topics)).index
    ax = yearly[selected].plot(figsize=(10, 5), marker='o', markersize=3)
    ax.set(xlabel='Year', ylabel='Mean topic proportion', title='Most variable LDA topics by year')
    ax.figure.tight_layout()
    ax.figure.savefig(out / 'topic_trends.png', dpi=150)
    plt.close(ax.figure)


def framing_model(df, args, out):
    # Exclude overlapping and other buckets to make a binary comparison.
    subset = df[df['bucket'].isin(['food_insecurity', 'mutual_aid'])].copy()
    y = (subset['bucket'] == 'mutual_aid').astype(int)
    if y.value_counts().size != 2 or y.value_counts().min() < 2:
        raise SystemExit('Framing classification requires at least two articles in each exclusive bucket.')
    # Stratified split and model settings are reconstructed defaults.
    X_train, X_test, y_train, y_test = train_test_split(
        subset['text'], y, test_size=args.test_frac, random_state=args.seed, stratify=y)
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=args.min_df,
                                  max_features=args.max_features, sublinear_tf=True)),
        ('clf', LogisticRegression(max_iter=2000, random_state=args.seed))])
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = pipe.predict(X_test)
    both_classes = y_test.nunique() == 2
    roc = roc_auc_score(y_test, prob) if both_classes else float('nan')
    ap = average_precision_score(y_test, prob) if both_classes else float('nan')
    with (out / 'framing_metrics.txt').open('w', encoding='utf-8') as f:
        f.write(f'ROC-AUC: {roc:.4f}\nPR-AUC (average precision): {ap:.4f}\n')
        f.write(f'Train: {len(y_train)}; Test: {len(y_test)}\n')
        f.write(f'Majority baseline accuracy: {y_test.value_counts(normalize=True).max():.4f}\n\n')
        f.write(classification_report(y_test, pred, labels=[0, 1],
                 target_names=['food_insecurity', 'mutual_aid'], zero_division=0))
        f.write('\nLabels are keyword-derived; performance is not independent validation of framing.\n')
    terms = pipe.named_steps['tfidf'].get_feature_names_out()
    coef = pipe.named_steps['clf'].coef_[0]
    order = np.argsort(coef)
    with (out / 'framing_top_terms.txt').open('w', encoding='utf-8') as f:
        for label, idx in [('mutual_aid', order[-25:][::-1]), ('food_insecurity', order[:25])]:
            f.write(f'Top terms: {label}\n')
            for i in idx:
                f.write(f'{terms[i]}\t{coef[i]:.4f}\n')
            f.write('\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/dataset.csv')
    p.add_argument('--out_dir', default='results')
    p.add_argument('--n_topics', type=int, default=10)
    p.add_argument('--min_df', type=int, default=2)
    p.add_argument('--max_features', type=int, default=50000)
    p.add_argument('--test_frac', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42, help='Classifier split/model seed (reconstructed)')
    p.add_argument('--lda_seed', type=int, default=0, help='LDA seed documented in the report')
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data).dropna(subset=['text', 'year', 'bucket']).reset_index(drop=True)
    df['text'] = df['text'].astype(str)
    topic_model(df, args, out)
    framing_model(df, args, out)
    print(f'Saved topic and framing outputs to {out}')


if __name__ == '__main__':
    main()

