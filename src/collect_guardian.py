"""Collect Guardian Open Platform articles, with deduplication and resume support."""
import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import requests

API = 'https://content.guardianapis.com/search'
# Reconstructed query terms; not verified against the original collection script.
FOOD_QUERY = '"food insecurity" OR "food poverty" OR "food bank" OR "food banks" OR "food pantry" OR "free school meals" OR hunger'
AID_QUERY = '"mutual aid" OR "community food" OR "community kitchen"'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='data/raw_guardian.jsonl')
    p.add_argument('--from_date', default='1999-01-01')
    p.add_argument('--to_date', default='2025-12-31')
    p.add_argument('--food_query', default=FOOD_QUERY)
    p.add_argument('--aid_query', default=AID_QUERY)
    p.add_argument('--page_size', type=int, default=50, choices=range(1, 51), metavar='1-50')
    p.add_argument('--polite_sleep', type=float, default=1.1)
    p.add_argument('--max_requests', type=int, default=450, help='Maximum requests per invocation; rerun to resume.')
    args = p.parse_args()
    key = os.environ.get('GUARDIAN_API_KEY')
    if not key:
        p.error('Set the GUARDIAN_API_KEY environment variable first.')
    start, end = date.fromisoformat(args.from_date), date.fromisoformat(args.to_date)
    if start > end or args.max_requests < 1 or args.polite_sleep < 0:
        p.error('Check date range, request limit and sleep interval.')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = out.with_suffix('.checkpoint.json')
    config = dict(from_date=args.from_date, to_date=args.to_date,
                  food_query=args.food_query, aid_query=args.aid_query, page_size=args.page_size)
    state = {'config': config, 'next_pages': {}}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding='utf-8'))
        if state['config'] != config:
            p.error('Collection settings changed. Use a new output path or remove the old raw file and checkpoint.')
        if not out.exists():
            p.error('Checkpoint exists but raw file is missing. Restore the raw file or remove the checkpoint.')
    seen = set()
    if out.exists():
        with out.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    seen.add(json.loads(line)['id'])
    calls = 0
    with requests.Session() as session, out.open('a', encoding='utf-8') as f:
        for year in range(start.year, end.year + 1):
            lo = max(start, date(year, 1, 1)).isoformat()
            hi = min(end, date(year, 12, 31)).isoformat()
            for label, query in [('food', args.food_query), ('aid', args.aid_query)]:
                task = f'{year}:{label}'
                page = state['next_pages'].get(task, 1)
                while page is not None:
                    if calls >= args.max_requests:
                        print(f'Request limit reached. Saved {len(seen)} unique articles; rerun the same command to resume.')
                        return
                    params = {'api-key': key, 'q': query, 'from-date': lo, 'to-date': hi,
                              'page': page, 'page-size': args.page_size, 'order-by': 'oldest',
                              'show-fields': 'bodyText,wordcount', 'show-tags': 'keyword'}
                    calls += 1
                    try:
                        response = session.get(API, params=params, timeout=60)
                    except requests.RequestException:
                        raise SystemExit('Network request failed. Rerun to resume; no credentials are printed.') from None
                    if response.status_code == 429:
                        print('API rate/quota limit reached. Rerun after the quota resets.')
                        return
                    if not response.ok:
                        raise SystemExit(f'Guardian API returned HTTP {response.status_code}. Check access and rerun.')
                    payload = response.json().get('response', {})
                    if payload.get('status') != 'ok':
                        raise SystemExit('Guardian API returned a non-ok response.')
                    for item in payload.get('results', []):
                        if item['id'] not in seen:
                            f.write(json.dumps(item, ensure_ascii=False) + '\n')
                            seen.add(item['id'])
                    f.flush()
                    page = page + 1 if page < int(payload.get('pages', 0)) else None
                    state['next_pages'][task] = page
                    tmp = checkpoint.with_suffix('.tmp')
                    tmp.write_text(json.dumps(state, indent=2), encoding='utf-8')
                    tmp.replace(checkpoint)
                    print(f'{task}: {len(seen)} unique articles saved', flush=True)
                    time.sleep(args.polite_sleep)
    print(f'Collection complete: {len(seen)} unique articles in {out}')


if __name__ == '__main__':
    main()

