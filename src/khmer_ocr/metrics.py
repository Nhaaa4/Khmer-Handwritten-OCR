"""Error rates. One implementation, used by evaluate.py and every notebook/model.

CER = character edit distance / reference characters, over Unicode code points (after clean_text).
WER = word edit distance / reference words, words split on spaces.
Corpus-level scores sum the edits over all lines before dividing (so long lines count more),
which is the standard definition. Per-script CER does the same within lines of one script.
"""
from typing import Dict, Iterable, List, Optional, Sequence

from .data import clean_text

SCRIPTS = ('khmer', 'latin', 'mixed')


def edit_distance(a: Sequence, b: Sequence) -> int:
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = clean_text(reference), clean_text(hypothesis)
    return edit_distance(ref, hyp) / max(len(ref), 1)


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = clean_text(reference).split(), clean_text(hypothesis).split()
    return edit_distance(ref, hyp) / max(len(ref), 1)


def corpus_scores(references: Sequence[str], hypotheses: Sequence[str],
                  scripts: Optional[Sequence[str]] = None) -> Dict[str, Optional[float]]:
    """-> {'n', 'cer', 'wer', 'cer_khmer', 'cer_latin', 'cer_mixed'}. A per-script value is None when no line
    of that script exists."""
    if len(references) != len(hypotheses):
        raise ValueError('references and hypotheses must have the same length')
    if scripts is not None and len(scripts) != len(references):
        raise ValueError('scripts must have the same length as references')
    char_err = chars = word_err = words = 0
    by_script: Dict[str, List[int]] = {s: [0, 0] for s in SCRIPTS}
    for k, (r, h) in enumerate(zip(references, hypotheses)):
        r, h = clean_text(r), clean_text(h)
        e = edit_distance(r, h)
        char_err, chars = char_err + e, chars + len(r)
        rw, hw = r.split(), h.split()
        word_err, words = word_err + edit_distance(rw, hw), words + len(rw)
        s = scripts[k] if scripts is not None else None
        if s in by_script:
            by_script[s][0] += e
            by_script[s][1] += len(r)
    out: Dict[str, Optional[float]] = {
        'n': len(references),
        'cer': char_err / chars if chars else None,
        'wer': word_err / words if words else None,
    }
    for s in SCRIPTS:
        e, n = by_script[s]
        out[f'cer_{s}'] = e / n if n else None
    return out
