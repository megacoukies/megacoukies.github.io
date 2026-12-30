"""Prépare la voix fabriquée par l'iPhone : Supertonic 3 (Core ML), voix F2.

Réduit les modèles (poids en 8 bits), les compile, mesure la part de mots seuls
reconnus par Whisper avant et après, et écrit :
- voix/essai3/ : page d'écoute et resultats.json ;
- /tmp/modele/ : fichiers à embarquer dans l'app (branche « modele »).

« modele.py reduire » s'arrête aux fichiers de l'app : cette partie marche sans
Mac. Le reste a besoin d'un Mac, seul capable de faire tourner les modèles.
"""
import html, json, os, random, re, shutil, subprocess, sys, unicodedata
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import soundfile as sf
from huggingface_hub import HfApi, snapshot_download

REPO, REVISION = 'FluidInference/supertonic-3-coreml', '2b5b939'
OUT, APP = Path('voix/essai3'), Path('/tmp/modele')
VOICE, RATE = 'F2', 44100
NAMES = ['DurationPredictor', 'TextEncoder', 'VectorEstimator', 'Vocoder']
full = next(c.commit_id for c in HfApi().list_repo_commits(REPO) if c.commit_id.startswith(REVISION))
src = Path(snapshot_download(REPO, revision=full, allow_patterns=[
    'DurationPredictor_v2.mlpackage/**', 'TextEncoder_v2.mlpackage/**', 'VectorEstimator_v2.mlpackage/**',
    'Vocoder.mlpackage/**', 'voice_styles/F2.json', '*.json', 'infer.py', 'LICENSE']))
sys.path.insert(0, str(src))
import infer

TEXTS = {
    'fr': ['chat', "l'écureuil", 'faire la grasse matinée', "J'ai complètement oublié de te rappeler hier soir."],
    'en': ['cat', 'squirrel', 'to get along with', "I completely forgot to call you back last night."],
    'es': ['perro', 'la ardilla', 'echar de menos', 'Se me olvidó por completo llamarte anoche.'],
    'de': ['Hund', 'das Eichhörnchen', 'sich auf etwas freuen', 'Ich habe gestern Abend völlig vergessen, dich anzurufen.'],
    'it': ['gatto', 'lo scoiattolo', "in bocca al lupo", 'Ieri sera mi sono completamente dimenticato di richiamarti.'],
    'pt': ['gato', 'o esquilo', 'ter saudades de', 'Esqueci-me completamente de te ligar ontem à noite.'],
}
LABELS = {'fr': 'Français', 'en': 'Anglais', 'es': 'Espagnol', 'de': 'Allemand', 'it': 'Italien', 'pt': 'Portugais'}


def folder(name, small):
    """Dossier attendu par infer.py : quatre modèles et deux fichiers json."""
    d = Path('/tmp') / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir()
    for f in ('tts.json', 'unicode_indexer.json'):
        shutil.copy(src / f, d)
    for n in NAMES:
        pkg = src / (f'{n}.mlpackage' if n == 'Vocoder' else f'{n}_v2.mlpackage')
        if small:
            model = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
            print(n, 'iOS', model.get_spec().specificationVersion, [(i.name) for i in model.get_spec().description.input], flush=True)
            config = cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode='linear_symmetric', weight_threshold=2048))
            cto.linear_quantize_weights(model, config=config).save(str(d / f'{n}.mlpackage'))
        else:
            shutil.copytree(pkg, d / f'{n}.mlpackage')
    return d


def size(p):
    return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())


def say(tts, text, lang):
    tts.rng = np.random.default_rng(1)
    wav, _ = tts.synthesize(text, src / 'voice_styles/F2.json', lang)
    loud = np.flatnonzero(np.abs(wav) > 0.01)
    return wav[max(0, loud[0] - 2000):loud[-1] + 4000] if len(loud) else wav


def plain(s):
    s = unicodedata.normalize('NFD', s.lower())
    return re.sub(r'[^a-z]', '', ''.join(c for c in s if not unicodedata.combining(c)).replace('ß', 'ss'))


OUT.mkdir(parents=True, exist_ok=True)
REDUCE = 'reduire' in sys.argv
versions = {'complet': folder('complet', False), 'leger': folder('leger', True)}
info = {'octets': {v: {n: size(d / f'{n}.mlpackage') for n in NAMES} for v, d in versions.items()}, 'mots': {}}
print(json.dumps(info, indent=1), flush=True)

# Fichiers pour l'app, tout de suite : utiles même si la mesure échoue.
shutil.rmtree(APP, ignore_errors=True)
APP.mkdir()
for n in NAMES:
    if REDUCE:
        shutil.copytree(versions['leger'] / f'{n}.mlpackage', APP / f'{n}.mlpackage')
    else:
        subprocess.run(['xcrun', 'coremlcompiler', 'compile', str(versions['leger'] / f'{n}.mlpackage'), str(APP)], check=True)
for f in ('tts.json', 'unicode_indexer.json', 'LICENSE', 'voice_styles/F2.json'):
    shutil.copy(src / f, APP)
print('app', size(APP), flush=True)
(APP / 'octets.json').write_text(json.dumps(info['octets'], indent=1))
if REDUCE:
    sys.exit()

voices = {v: infer.Supertonic3TTS(d, ct.ComputeUnit.CPU_ONLY) for v, d in versions.items()}
page = ['<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Voix 2, complète et légère</title><style>body{font:17px system-ui;max-width:640px;margin:24px auto;padding:0 16px;'
        'background:#0e0e10;color:#fff}h2{margin-top:32px}p{color:#aaa}div{margin:12px 0}audio{width:100%}</style><h1>Voix 2</h1>']
for lang, texts in TEXTS.items():
    page.append(f'<h2>{LABELS[lang]}</h2><p>{html.escape(" · ".join(texts))}</p>')
    for v, tts in voices.items():
        gap = np.zeros(int(RATE * 0.7), dtype=np.float32)
        sf.write('/tmp/a.wav', np.concatenate([x for t in texts for x in (say(tts, t, lang), gap)]), RATE)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', '/tmp/a.wav', '-af', 'loudnorm=I=-16:TP=-1.5',
                        '-ac', '1', '-b:a', '64k', f'{OUT}/{lang}-{v}.mp3'], check=True)
        page.append(f'<div>{"Version complète" if v == "complet" else "Version légère"}<audio controls preload="none" src="{lang}-{v}.mp3"></audio></div>')
(OUT / 'index.html').write_text('\n'.join(page), encoding='utf-8')

from faster_whisper import WhisperModel
whisper = WhisperModel('small', compute_type='int8')
random.seed(7)
catalog = json.loads(Path('outils/textes.json').read_text(encoding='utf-8'))
for lang in TEXTS:
    words = random.sample([t for t in catalog[lang] if re.fullmatch(r"[^\W\d_]{3,}", t)], 50)
    result = {}
    for v, tts in voices.items():
        missed = []
        for w in words:
            sf.write('/tmp/w.wav', say(tts, w, lang), RATE)
            parts, _ = whisper.transcribe('/tmp/w.wav', language=lang, beam_size=5)
            text = ' '.join(p.text for p in parts)
            if plain(text) != plain(w):
                missed.append([w, text.strip()])
        result[v] = {'reconnus': 50 - len(missed), 'rates': missed}
    info['mots'][lang] = result
    print(lang, {v: r['reconnus'] for v, r in result.items()}, flush=True)
    (OUT / 'resultats.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
