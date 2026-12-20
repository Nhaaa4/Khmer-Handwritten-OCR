"""Score a model on a split.

    python -m khmer_ocr.evaluate --model svtrv2 --split val

Writes (unless --limit is used):
    results/scores_<split>.csv                 one row per model, replaced when you re-run that model
    results/predictions/<model>_<split>.csv    line_id, prediction
The test split is for the final report only: it needs --confirm-test.
"""
import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

from .data import REPO_ROOT, load_split
from .hub import fetch_weights
from .metrics import corpus_scores
from .registry import get_recognizer, keys

SCORE_FIELDS = ['model', 'n', 'cer', 'wer', 'cer_khmer', 'cer_latin', 'cer_mixed']


def _fmt(v):
    return '' if v is None else (str(v) if isinstance(v, int) else f'{v:.6f}')


def update_scores(path: Path, row: Dict) -> None:
    """Insert or replace this model's row, keeping other models' rows."""
    rows: List[Dict] = []
    if path.is_file():
        with open(path, encoding='utf-8', newline='') as fh:
            rows = [r for r in csv.DictReader(fh) if r['model'] != row['model']]
    rows.append({k: _fmt(row.get(k)) if k != 'model' else row['model'] for k in SCORE_FIELDS})
    rows.sort(key=lambda r: r['model'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=SCORE_FIELDS)
        w.writeheader()
        w.writerows(rows)


def write_predictions(path: Path, line_ids: List[str], predictions: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['line_id', 'prediction'])
        w.writerows(zip(line_ids, predictions))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m khmer_ocr.evaluate', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=keys())
    ap.add_argument('--split', required=True, choices=['val', 'test'])
    ap.add_argument('--limit', type=int, help='only the first N lines; prints scores but writes no files')
    ap.add_argument('--results-dir', type=Path, default=REPO_ROOT / 'results')
    ap.add_argument('--confirm-test', action='store_true', help='required for --split test (final report only)')
    args = ap.parse_args(argv)

    if args.split == 'test' and not args.confirm_test:
        print('The test split is used once, for the final report. Re-run with --confirm-test if this is it.', file=sys.stderr)
        return 2

    fetch_weights([args.model], log=lambda m: print(m, file=sys.stderr))     # only downloads what is missing
    rec = get_recognizer(args.model)
    status = rec.status()
    if not status.ready:
        print(f'Model "{args.model}" cannot run: {status.detail}', file=sys.stderr)
        for m in status.missing:
            print(f'  missing: {m}', file=sys.stderr)
        return 2

    samples = load_split(args.split)
    if args.limit:
        samples = samples[:args.limit]
    rec.ensure_loaded()

    preds, t0 = [], time.perf_counter()
    for i, s in enumerate(samples, 1):
        preds.append(rec.predict(s.open()))
        if i % 50 == 0 or i == len(samples):
            print(f'  {i}/{len(samples)}', file=sys.stderr)
    seconds = time.perf_counter() - t0

    scores = corpus_scores([s.text for s in samples], preds, [s.script for s in samples])
    print(f'\n{args.model} on {args.split}: {len(samples)} lines in {seconds:.1f}s ({1000 * seconds / len(samples):.0f} ms/line)')
    for k in SCORE_FIELDS[2:]:
        print(f'  {k:10s} {"n/a (no such lines)" if scores[k] is None else f"{scores[k] * 100:.2f}%"}')

    if args.limit:
        print('\n--limit used: nothing written.')
        return 0
    out = args.results_dir
    update_scores(out / f'scores_{args.split}.csv', {'model': args.model, **scores})
    write_predictions(out / 'predictions' / f'{args.model}_{args.split}.csv', [s.line_id for s in samples], preds)
    print(f'\nwrote {out / f"scores_{args.split}.csv"} and predictions/{args.model}_{args.split}.csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
