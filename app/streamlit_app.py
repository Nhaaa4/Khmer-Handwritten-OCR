"""Demo: upload a handwritten line, see what every available model reads.

    streamlit run app/streamlit_app.py        (from the repository root)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT / 'src', ROOT):          # lets the app run even before `pip install -e .`
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from khmer_ocr.hub import fetch_weights  # noqa: E402
from khmer_ocr.registry import all_recognizers  # noqa: E402
from utils import InvalidImage, load_upload, to_docx  # noqa: E402

st.set_page_config(page_title='KhmerOCR Studio', page_icon='📝', layout='centered')
st.markdown(f'<style>{(HERE / "static" / "style.css").read_text()}</style>', unsafe_allow_html=True)


@st.cache_resource(show_spinner='Loading models…')
def get_models():
    """Load every model that can run once per server, so timings exclude weight loading."""
    fetch_weights()        # downloads any weights missing locally from Hugging Face (nothing is overwritten)
    models = all_recognizers()
    for m in models:
        if m.status().ready:
            try:
                m.ensure_loaded()
            except Exception:
                pass      # surfaces later as that model's own error
    return models


def samples():
    return sorted(p for p in (HERE / 'samples').glob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})[:3]


def copy_button(text: str, key: str):
    """Streamlit has no clipboard API, so a tiny HTML button does it (falls back to execCommand)."""
    components.html(f"""
    <style>body{{margin:0}}</style>
    <button id="b" style="width:100%;height:40px;white-space:nowrap;font:400 14px 'Source Sans',system-ui,sans-serif;border-radius:.5rem;
      cursor:pointer;border:1px solid rgba(49,51,63,.2);background:#fff;color:#0f172a">Copy</button>
    <script>
      const t = {json.dumps(text)}, b = document.getElementById('b');
      b.onclick = async () => {{
        let ok = true;
        try {{ await navigator.clipboard.writeText(t); }}
        catch (e) {{ const a = document.createElement('textarea'); a.value = t; document.body.append(a); a.select();
          try {{ ok = document.execCommand('copy'); }} catch (_) {{ ok = false; }} a.remove(); }}
        b.textContent = ok ? 'Copied' : 'Copy failed'; setTimeout(() => b.textContent = 'Copy', 1500);
      }};
    </script>""", height=42)


# ------------------------------------------------------------------ header
st.markdown('<div class="brand"><span class="logo">📝</span><span>KhmerOCR <b>Studio</b></span></div>', unsafe_allow_html=True)
st.title('Read Khmer handwriting')
st.markdown('<p class="sub">Upload a handwritten line and see what each model reads.</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------ guide
if not st.session_state.get('guide_hidden'):
    with st.container(border=True):
        cols = st.columns(3)
        for col, (n, title, text) in zip(cols, [
            (1, 'Add a photo', 'One line of handwriting, cropped close.'),
            (2, 'Press Extract', 'Every model reads it at once.'),
            (3, 'Copy the text', 'Fix any mistakes, then copy or download.'),
        ]):
            col.markdown(f'<div class="step"><span class="n">{n}</span><p><b>{title}</b>{text}</p></div>', unsafe_allow_html=True)
        if st.button('Hide guide', type='tertiary', key='hide_guide'):
            st.session_state.guide_hidden = True
            st.rerun()
elif st.button('Show guide', type='tertiary', key='show_guide'):
    st.session_state.guide_hidden = False
    st.rerun()

# ------------------------------------------------------------------ image
uploaded = st.file_uploader('Handwritten line image', type=['png', 'jpg', 'jpeg'], label_visibility='collapsed',
                            help='PNG or JPG, up to 10 MB')
raw, name = None, None
if uploaded is not None:
    st.session_state.pop('sample', None)
    raw, name = uploaded.getvalue(), uploaded.name
elif st.session_state.get('sample'):
    name, raw = st.session_state['sample']

image = None
if raw:
    try:
        image = load_upload(raw)
    except InvalidImage as e:
        st.error(str(e))
if image:
    with st.container(key='pin'):        # stays at the top of the screen while the results scroll underneath
        st.image(image.pil, use_container_width=True)
        c1, c2 = st.columns([5, 1], vertical_alignment='center')
        c1.caption(f'**{name}** · {len(raw) / 1024:.0f} KB')
        if uploaded is None and c2.button('Remove', key='rm_sample'):
            st.session_state.pop('sample', None)
            st.rerun()
elif raw is None and samples():
    st.caption('No image? Click a sample to try it:')
    for i, (col, p) in enumerate(zip(st.columns(3), samples()), 1):
        with col, st.container(key=f'sample_{i}'):       # the button is stretched invisibly over the image
            st.image(str(p), use_container_width=True)
            if st.button(f'Try sample {i}', key=f'pick_{i}'):
                st.session_state['sample'] = (p.name, p.read_bytes())
                st.rerun()

# ------------------------------------------------------------------ run
if st.button('Extract text', type='primary', use_container_width=True, disabled=image is None):
    models = get_models()
    results = []
    with st.spinner('Reading handwriting…'):
        for m in models:
            st_ = m.status()
            base = {'id': m.name, 'name': m.label}
            if not st_.ready:
                results.append({**base, 'ok': False, 'error': st_.detail, 'missing': st_.missing})
                continue
            try:
                t0 = time.perf_counter()
                pred = m.predict_detailed(image.pil)
                ms = (time.perf_counter() - t0) * 1000
            except Exception as e:
                results.append({**base, 'ok': False, 'error': f'{type(e).__name__}: {e}', 'missing': []})
                continue
            results.append({**base, 'ok': True, 'text': pred.text, 'ms': ms, 'confidence': pred.confidence})
    st.session_state['run'] = {'key': hashlib.sha1(raw).hexdigest(), 'id': time.time_ns(), 'results': results, 'filename': name}

# ------------------------------------------------------------------ results (stacked vertically)
run = st.session_state.get('run')
if run and image and run['key'] == hashlib.sha1(raw).hexdigest():
    stem = Path(run['filename']).stem or 'khmer-ocr'
    st.write('')
    with st.container(height=560, border=False, key='results'):      # scrolls on its own
        for r in (r for r in run['results'] if r['ok']):
            with st.container(border=True):
                head, pill = st.columns([4, 1], vertical_alignment='center')
                head.markdown(f'**{r["name"]}**')
                pill.markdown('<div style="text-align:right"><span class="pill ok">Done</span></div>', unsafe_allow_html=True)
                key = f'txt_{run["id"]}_{r["id"]}'
                text = st.text_area(f'Extracted text from {r["name"]}', value=r['text'], key=key, label_visibility='collapsed',
                                    height=100, placeholder='No text found')
                bits = [f'Time <b>{r["ms"]:.0f} ms</b>']
                if r['confidence'] is not None:
                    bits.append(f'Confidence <b>{r["confidence"] * 100:.1f}%</b>')
                st.markdown('<div class="stats">' + ' &nbsp;·&nbsp; '.join(bits) + '</div>', unsafe_allow_html=True)
                b1, b2, b3, _ = st.columns([1, 1, 1, 3])
                with b1:
                    copy_button(text, key)
                b2.download_button('TXT', text.encode('utf-8'), f'{stem}-{r["id"]}.txt', 'text/plain', key=f'txt_dl_{key}', use_container_width=True, disabled=not text)
                b3.download_button('DOCX', to_docx(text, run['filename']), f'{stem}-{r["id"]}.docx',
                                   'application/vnd.openxmlformats-officedocument.wordprocessingml.document', key=f'docx_dl_{key}',
                                   use_container_width=True, disabled=not text)
        not_run = [r for r in run['results'] if not r['ok']]
        if not_run:
            with st.expander(f'{len(not_run)} model{"s" if len(not_run) != 1 else ""} did not run'):
                for r in not_run:
                    st.markdown(f'**{r["name"]}**: {r["error"]}')
                    for item in r['missing']:
                        st.code(item, language=None)
