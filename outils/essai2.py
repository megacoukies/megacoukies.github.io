"""Essai d'une voix fabriquée sur le téléphone (Supertonic 3).

Écrit voix/essai2/ : une page d'écoute, et resultats.json (taille des modèles,
part des mots seuls reconnus par Whisper, comparée à nos enregistrements).
"""
import html, inspect, json, os, random, re, shutil, subprocess, time, traceback, unicodedata

import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download
from supertonic import TTS

import voix

OUT = 'voix/essai2'
RATE = 44100
VOICES = ['F1', 'F2', 'F3', 'M1', 'M3']
TEXTS = {
    'fr': ['chat', "l'écureuil", 'faire la grasse matinée', "J'ai complètement oublié de te rappeler hier soir."],
    'en': ['cat', 'squirrel', 'to get along with', "I completely forgot to call you back last night."],
    'es': ['perro', 'la ardilla', 'echar de menos', 'Se me olvidó por completo llamarte anoche.'],
    'de': ['Hund', 'das Eichhörnchen', 'sich auf etwas freuen', 'Ich habe gestern Abend völlig vergessen, dich anzurufen.'],
    'it': ['gatto', 'lo scoiattolo', "in bocca al lupo", 'Ieri sera mi sono completamente dimenticato di richiamarti.'],
    'pt': ['gato', 'o esquilo', 'ter saudades de', 'Esqueci-me completamente de te ligar ontem à noite.'],
}
NAMES = {'fr': 'Français', 'en': 'Anglais', 'es': 'Espagnol', 'de': 'Allemand', 'it': 'Italien', 'pt': 'Portugais'}
info = {}


def say(tts, text, lang, voice, steps=10):
    wav, _ = tts.synthesize(text=text, lang=lang, voice_style=tts.get_voice_style(voice_name=voice), total_steps=steps)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    loud = np.flatnonzero(np.abs(wav) > 0.01)
    return wav[max(0, loud[0] - 2000):loud[-1] + 4000] if len(loud) else wav


def clip(tts, lang, voice, name):
    gap = np.zeros(int(RATE * 0.7), dtype=np.float32)
    sf.write('/tmp/a.wav', np.concatenate([x for t in TEXTS[lang] for x in (say(tts, t, lang, voice), gap)]), RATE)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', '/tmp/a.wav', '-af', 'loudnorm=I=-16:TP=-1.5',
                    '-ac', '1', '-b:a', '64k', f'{OUT}/{name}.mp3'], check=True)


def plain(s):
    s = unicodedata.normalize('NFD', s.lower())
    return re.sub(r'[^a-z]', '', ''.join(c for c in s if not unicodedata.combining(c)).replace('ß', 'ss'))


os.makedirs(OUT, exist_ok=True)
print(inspect.signature(TTS.__init__), inspect.signature(TTS.synthesize), flush=True)
try:
    tts = TTS(auto_download=True)
except Exception:
    traceback.print_exc()
    path = snapshot_download('supertone-oss-archive/supertonic-3')
    os.makedirs(os.path.expanduser('~/.cache'), exist_ok=True)
    shutil.copytree(path, os.path.expanduser('~/.cache/supertonic3'), dirs_exist_ok=True)
    tts = TTS(auto_download=False)

sizes = {}
for root, _, files in os.walk(os.path.expanduser('~/.cache/supertonic3'), followlinks=True):
    for f in files:
        p = os.path.join(root, f)
        if os.path.getsize(p) > 100000:
            sizes[os.path.relpath(p, os.path.expanduser('~/.cache/supertonic3'))] = os.path.getsize(p)
info['fichiers'] = sizes
print(json.dumps(sizes, indent=1), flush=True)

page = ['<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Essai des voix</title><style>body{font:17px system-ui;max-width:640px;margin:24px auto;padding:0 16px;'
        'background:#0e0e10;color:#fff}h2{margin-top:32px}p{color:#aaa}div{margin:12px 0}audio{width:100%}</style>'
        '<h1>Voix fabriquées par le téléphone</h1><p>Chaque extrait contient deux mots, une expression et une phrase.</p>']
for lang in TEXTS:
    page.append(f'<h2>{NAMES[lang]}</h2><p>{html.escape(" · ".join(TEXTS[lang]))}</p>')
    for i, voice in enumerate(VOICES):
        start = time.time()
        clip(tts, lang, voice, f'{lang}-{voice}')
        print(lang, voice, round(time.time() - start, 1), 's', flush=True)
        page.append(f'<div>Voix {i + 1} ({"femme" if voice[0] == "F" else "homme"})<audio controls preload="none" src="{lang}-{voice}.mp3"></audio></div>')
with open(f'{OUT}/index.html', 'w', encoding='utf-8') as f:
    f.write('\n'.join(page))

from faster_whisper import WhisperModel
whisper = WhisperModel('small', compute_type='int8')


def heard(path, lang):
    parts, _ = whisper.transcribe(path, language=lang, beam_size=5)
    return ' '.join(p.text for p in parts)


random.seed(7)
with open('outils/textes.json', encoding='utf-8') as f:
    catalog = json.load(f)
info['mots'] = {}
for lang in TEXTS:
    words = random.sample([t for t in catalog[lang] if re.fullmatch(r"[^\W\d_]{3,}", t)], 50)
    score, missed = {'nous': 0, 'telephone': 0}, []
    for w in words:
        ours = plain(heard(f'voix/{lang}/{voix.fingerprint(w)}.mp3', lang)) == plain(w)
        sf.write('/tmp/w.wav', say(tts, w, lang, 'F1'), RATE)
        text = heard('/tmp/w.wav', lang)
        ok = plain(text) == plain(w)
        score['nous'] += ours
        score['telephone'] += ok
        if not ok:
            missed.append([w, text.strip(), ours])
    info['mots'][lang] = {**score, 'sur': len(words), 'rates': missed}
    print(lang, score, missed, flush=True)
with open(f'{OUT}/resultats.json', 'w', encoding='utf-8') as f:
    json.dump(info, f, ensure_ascii=False, indent=1)
