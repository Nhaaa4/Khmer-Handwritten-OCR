"""Shared code: data loading, metrics, registry, evaluate CLI."""
import csv
import io
from pathlib import Path

import pytest
from PIL import Image

from khmer_ocr import data, metrics
from khmer_ocr.data import Sample, clean_text, detect_script, load_split, samples_from_records
from khmer_ocr.evaluate import main as evaluate_main, update_scores
from khmer_ocr.registry import REGISTRY, get_recognizer, keys

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (data.DATA_DIR / 'val' / 'metadata.csv').is_file()
needs_data = pytest.mark.skipif(not HAS_DATA, reason='dataset not present')


# ---------------------------------------------------------------- data.py
def test_clean_text_is_nfc_without_zero_width_spaces():
    assert clean_text('  ក\u200bខ ') == 'កខ'
    assert clean_text('e\u0301') == '\u00e9'          # NFC composes
    assert clean_text(None) == ''


def test_detect_script():
    assert detect_script('ក្ខ ១២៣') == 'khmer'
    assert detect_script('abc 123') == 'latin'
    assert detect_script('ក abc') == 'mixed'
    assert detect_script('123 .,') == 'other'


@needs_data
def test_split_sizes_and_script_column_match_the_dataset_card():
    sizes = {s: len(load_split(s)) for s in ('train', 'val', 'test')}
    assert sizes == {'train': 1606, 'val': 194, 'test': 217}
    val = load_split('val')
    assert all(s.image_path.is_file() and s.text == clean_text(s.text) and s.script for s in val)


@needs_data
def test_detect_script_agrees_with_dataset_labels_except_one_known_line():
    wrong = [s.line_id for sp in ('train', 'val', 'test') for s in load_split(sp) if detect_script(s.text) != s.script]
    assert wrong == ['P-LU4PFL_14.png']                 # the line containing '÷'


def test_missing_data_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match='data/README.md'):
        load_split('val', root=tmp_path)


def test_loader_fails_loudly_on_a_missing_image(tmp_path):
    (tmp_path / 'val').mkdir()
    (tmp_path / 'val' / 'metadata.csv').write_text('file_name,text\nnope.png,ក\n', encoding='utf-8')
    with pytest.raises(FileNotFoundError, match='nope.png'):
        load_split('val', root=tmp_path)


def test_extra_dataset_records_loader():
    img = Image.new('RGB', (10, 10))
    out = list(samples_from_records([{'image': img, 'text': ' ក\u200b ', 'x': 1}], id_prefix='demo'))
    assert out[0].text == 'ក' and out[0].script == 'khmer' and out[0].open().size == (10, 10)


def test_script_column_is_optional(tmp_path):
    (tmp_path / 'train').mkdir()
    Image.new('RGB', (5, 5)).save(tmp_path / 'train' / 'a.png')
    (tmp_path / 'train' / 'metadata.csv').write_text('file_name,text\na.png,ក\n', encoding='utf-8')
    assert load_split('train', root=tmp_path)[0].script == 'khmer'


# ---------------------------------------------------------------- metrics.py
def test_cer_wer_basics():
    assert metrics.cer('abc', 'abc') == 0
    assert metrics.cer('abc', 'abd') == pytest.approx(1 / 3)
    assert metrics.cer('abc', '') == 1
    assert metrics.wer('a b c', 'a x c') == pytest.approx(1 / 3)
    assert metrics.cer('', '') == 0


def test_cer_cleans_both_sides():
    assert metrics.cer('ក\u200bខ', 'កខ ') == 0


def test_corpus_scores_weights_by_length_and_splits_by_script():
    refs = ['abcd', 'កខ']                  # 4 chars latin, 2 chars khmer
    hyps = ['abxd', 'ក']                   # 1 edit,        1 edit
    s = metrics.corpus_scores(refs, hyps, ['latin', 'khmer'])
    assert s['cer'] == pytest.approx(2 / 6)
    assert s['cer_latin'] == pytest.approx(1 / 4) and s['cer_khmer'] == pytest.approx(1 / 2)
    assert s['cer_mixed'] is None and s['n'] == 2
    with pytest.raises(ValueError):
        metrics.corpus_scores(['a'], [])


# ---------------------------------------------------------------- registry.py / base.py
def test_registry_has_the_team_models_and_each_resolves():
    assert {'netra', 'kiri', 'trocr', 'crnn', 'svtrv2', 'doctr'} <= set(keys())
    for k in keys():
        rec = get_recognizer(k)
        assert rec.name == k and rec.status().state in {'ready', 'unavailable', 'not_implemented'}


def test_model_without_weights_reports_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv('TROCR_DIR', str(tmp_path))                 # an empty folder: no weights
    status = get_recognizer('trocr').status()
    assert status.state == 'unavailable' and status.missing


def test_unknown_model_is_a_clear_error():
    with pytest.raises(KeyError, match='Available'):
        get_recognizer('nope')


def test_netra_is_missing_weights_message_is_clear(monkeypatch, tmp_path):
    from models.netra_baseline.recognizer import NetraRecognizer
    monkeypatch.setenv('NETRA_DIR', str(tmp_path))
    st = NetraRecognizer().status()
    assert st.state == 'unavailable' and len(st.missing) == 2


def test_model_labels_say_how_each_was_built():
    labels = {k: get_recognizer(k).label for k in ('svtrv2', 'kiri', 'crnn', 'netra')}
    assert 'fine-tuned' in labels['svtrv2'] and 'fine-tuned' in labels['kiri']
    assert 'scratch' in get_recognizer('crnn').display_name and 'pretrained' in labels['netra']


# ---------------------------------------------------------------- svtrv2 (real model)
SVTR_OK = get_recognizer('svtrv2').status().ready


@pytest.mark.skipif(not (SVTR_OK and HAS_DATA), reason='svtrv2 weights or dataset not present')
def test_svtrv2_reads_a_real_line_and_scores_well():
    rec = get_recognizer('svtrv2')
    s = load_split('val')[0]
    pred = rec.predict_detailed(s.open())
    assert pred.text and 0 < pred.confidence <= 1
    assert metrics.cer(s.text, pred.text) < 0.5


@pytest.mark.parametrize('key', ['kiri', 'crnn', 'netra'])
def test_other_real_models_read_a_line(key):
    rec = get_recognizer(key)
    if not (rec.status().ready and HAS_DATA):
        pytest.skip(f'{key} weights/packages or dataset not present')
    s = load_split('val')[0]
    text = rec.predict(s.open())
    assert text and (key == 'netra' or metrics.cer(s.text, text) < 0.5)   # netra is a zero-shot baseline: bad on handwriting by design


# ---------------------------------------------------------------- evaluate.py
def test_update_scores_replaces_only_that_models_row(tmp_path):
    f = tmp_path / 'scores_val.csv'
    update_scores(f, {'model': 'a', 'n': 10, 'cer': 0.5, 'wer': 0.9, 'cer_khmer': 0.5, 'cer_latin': None, 'cer_mixed': None})
    update_scores(f, {'model': 'b', 'n': 10, 'cer': 0.2, 'wer': 0.4, 'cer_khmer': 0.2, 'cer_latin': None, 'cer_mixed': None})
    update_scores(f, {'model': 'a', 'n': 10, 'cer': 0.1, 'wer': 0.3, 'cer_khmer': 0.1, 'cer_latin': None, 'cer_mixed': None})
    rows = list(csv.DictReader(open(f)))
    assert [r['model'] for r in rows] == ['a', 'b'] and rows[0]['cer'] == '0.100000' and rows[0]['cer_latin'] == ''


def test_test_split_needs_explicit_confirmation(capsys):
    assert evaluate_main(['--model', 'svtrv2', '--split', 'test']) == 2
    assert 'confirm-test' in capsys.readouterr().err


def test_evaluate_refuses_models_that_cannot_run(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv('TROCR_DIR', str(tmp_path))
    assert evaluate_main(['--model', 'trocr', '--split', 'val']) == 2
    assert 'cannot run' in capsys.readouterr().err


@pytest.mark.skipif(not (SVTR_OK and HAS_DATA), reason='svtrv2 weights or dataset not present')
def test_evaluate_end_to_end_writes_the_result_files(tmp_path):
    assert evaluate_main(['--model', 'svtrv2', '--split', 'val', '--results-dir', str(tmp_path)]) == 0
    rows = list(csv.DictReader(open(tmp_path / 'scores_val.csv')))
    assert rows[0]['model'] == 'svtrv2' and rows[0]['n'] == '194' and float(rows[0]['cer']) < 0.15
    pred = list(csv.reader(open(tmp_path / 'predictions' / 'svtrv2_val.csv')))
    assert pred[0] == ['line_id', 'prediction'] and len(pred) == 195


@pytest.mark.skipif(not (SVTR_OK and HAS_DATA), reason='svtrv2 weights or dataset not present')
def test_limit_writes_nothing(tmp_path):
    assert evaluate_main(['--model', 'svtrv2', '--split', 'val', '--limit', '3', '--results-dir', str(tmp_path)]) == 0
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- hub.py
def test_fetch_weights_downloads_only_missing_files(tmp_path, monkeypatch):
    import huggingface_hub
    from khmer_ocr import hub
    monkeypatch.delenv('KHMER_OCR_NO_DOWNLOAD', raising=False)
    monkeypatch.setenv('KIRI_DIR', str(tmp_path))
    (tmp_path / 'vocab.json').write_text('local')                 # already there: must be kept
    got = []
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download',
                        lambda repo, f, local_dir: got.append((repo, f)) or (Path(local_dir) / f).write_text('x'))
    assert hub.fetch_weights(['kiri'], log=lambda m: None) == {'kiri': 'downloaded'}
    assert sorted(f for _, f in got) == ['model.safetensors', 'model_meta.json']
    assert (tmp_path / 'vocab.json').read_text() == 'local'
    assert hub.fetch_weights(['kiri'], log=lambda m: None) == {'kiri': 'ok'}      # nothing left to fetch


def test_fetch_weights_reports_errors_instead_of_raising(tmp_path, monkeypatch):
    import huggingface_hub
    from khmer_ocr import hub
    monkeypatch.delenv('KHMER_OCR_NO_DOWNLOAD', raising=False)
    monkeypatch.setenv('CRNN_DIR', str(tmp_path))
    def boom(*a, **k):
        raise OSError('offline')
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', boom)
    assert 'offline' in hub.fetch_weights(['crnn'], log=lambda m: None)['crnn']


def test_fetch_weights_can_be_disabled(monkeypatch):
    from khmer_ocr import hub
    monkeypatch.setenv('KHMER_OCR_NO_DOWNLOAD', '1')
    assert 'disabled' in hub.fetch_weights(['kiri'])['kiri']
