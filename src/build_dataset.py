"""Convert Guardian JSONL into a cleaned, keyword-labelled CSV dataset."""
import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

# Reconstructed keyword rules, not independently annotated framing labels.
FOOD = re.compile(r'\b(?:food insecur\w*|food poverty|food banks?|food pantr(?:y|ies)|free school meals?|school meals?|hunger|hungry|food parcels?|food aid)\b', re.I)
AID = re.compile(r'\b(?:mutual[ -]aid|community kitchens?|community food|community fridges?|solidarity networks?)\b', re.I)


def clean(text):
    text = html.unescape(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return ' '.join(text.split())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', default='data/raw_guardian.jsonl')
    p.add_argument('--out_csv', default='data/dataset.csv')
    args = p.parse_args()
    rows = []
    with open(args.raw, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            fields = item.get('fields') or {}
            title = item.get('webTitle') or ''
            body = fields.get('bodyText') or ''
            if not body.strip():
                continue
            raw = title + '\n' + body
            food, aid = bool(FOOD.search(raw)), bool(AID.search(raw))
            bucket = 'both' if food and aid else 'food_insecurity' if food else 'mutual_aid' if aid else 'other'
            rows.append(dict(id=item['id'], title=title, date=item.get('webPublicationDate'),
                             section=item.get('sectionName'), url=item.get('webUrl'),
                             wordcount=fields.get('wordcount'), text_raw=raw, text=clean(raw),
                             bucket=bucket))
    if not rows:
        raise SystemExit('No articles with body text were found.')
    df = pd.DataFrame(rows).drop_duplicates('id')
    df['date'] = pd.to_datetime(df['date'], utc=True, errors='coerce')
    df = df.dropna(subset=['date'])
    df = df[df['text'].str.strip().ne('')].copy()
    df['year'] = df['date'].dt.year
    df = df.sort_values(['date', 'id']).reset_index(drop=True)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f'Saved {len(df)} articles to {out}')
    print(df['bucket'].value_counts().to_string())


if __name__ == '__main__':
    main()

