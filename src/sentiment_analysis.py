"""Score lexical sentiment with VADER and aggregate by time and framing bucket."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def summarise(df, key):
    return df.groupby(key, dropna=False).agg(
        n_articles=('compound', 'size'), mean_compound=('compound', 'mean'),
        median_compound=('compound', 'median'), mean_pos=('pos', 'mean'),
        mean_neg=('neg', 'mean'), mean_neu=('neu', 'mean'),
        positive_share=('sentiment', lambda x: (x == 'positive').mean()),
        negative_share=('sentiment', lambda x: (x == 'negative').mean()),
        neutral_share=('sentiment', lambda x: (x == 'neutral').mean())).reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/dataset.csv')
    p.add_argument('--out_dir', default='results')
    p.add_argument('--time_grain', choices=['year', 'month'], default='year')
    p.add_argument('--max_chars', type=int, default=4000)
    p.add_argument('--sample', type=int, default=None)
    p.add_argument('--bucket', default=None, help='Comma-separated bucket filter')
    args = p.parse_args()
    if args.max_chars < 1 or (args.sample is not None and args.sample < 1):
        p.error('max_chars and sample must be positive')
    df = pd.read_csv(args.data)
    text_col = 'text_raw' if 'text_raw' in df else 'text'
    if args.bucket:
        df = df[df['bucket'].isin(args.bucket.split(','))]
    df = df.dropna(subset=[text_col]).copy()
    if args.sample is not None and len(df) > args.sample:
        df = df.sample(args.sample, random_state=42)
    df = df.reset_index(drop=True)
    if df.empty:
        raise SystemExit('No articles available to score.')
    analyzer = SentimentIntensityAnalyzer()
    scores = [analyzer.polarity_scores(t[:args.max_chars]) for t in df[text_col].astype(str)]
    df = pd.concat([df, pd.DataFrame(scores)], axis=1)
    df['sentiment'] = df['compound'].map(lambda v: 'positive' if v > 0.05 else 'negative' if v < -0.05 else 'neutral')
    if args.time_grain == 'year' and 'year' in df:
        df['year'] = pd.to_numeric(df['year'], errors='coerce')
    else:
        dates = pd.to_datetime(df['date'], errors='coerce', utc=True)
        df[args.time_grain] = dates.dt.year if args.time_grain == 'year' else dates.dt.strftime('%Y-%m')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'sentiment_scored.csv', index=False)
    trend = summarise(df.dropna(subset=[args.time_grain]), args.time_grain)
    trend.to_csv(out / f'sentiment_by_{args.time_grain}.csv', index=False)
    if 'bucket' in df:
        summarise(df, 'bucket').to_csv(out / 'sentiment_by_bucket.csv', index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(trend[args.time_grain], trend['mean_compound'], marker='o', markersize=3)
    ax.axhline(0, color='grey', linestyle='--', linewidth=1)
    ax.set(xlabel=args.time_grain.capitalize(), ylabel='Mean VADER compound score',
           title=f'Lexical sentiment by {args.time_grain}')
    if args.time_grain == 'month':
        ax.tick_params(axis='x', labelrotation=90)
        ax.set_xticks(ax.get_xticks()[::max(1, len(trend)//12)])
    fig.tight_layout()
    fig.savefig(out / f'sentiment_trend_{args.time_grain}.png', dpi=150)
    plt.close(fig)
    print(f'Scored {len(df)} articles; saved sentiment outputs to {out}')


if __name__ == '__main__':
    main()

