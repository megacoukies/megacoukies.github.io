"""Quelques extraits par langue, pour choisir les voix de CardCraft."""
import os, subprocess, traceback

import numpy as np
import soundfile as sf
from kokoro import KPipeline

OUT = 'voix/essai'
TEXTS = {
    'en': ['house', 'to look forward to', 'How was your weekend?'],
    'fr': ['la maison', 'avoir hâte de', 'Comment était ton week-end ?'],
    'es': ['la casa', 'tener ganas de', '¿Qué tal el fin de semana?'],
    'it': ['la casa', "non vedere l'ora di", "Com'è andato il fine settimana?"],
    'de': ['das Haus', 'sich freuen auf', 'Wie war dein Wochenende?'],
    'pt': ['a casa', 'estar ansioso por', 'Como foi o teu fim de semana?'],
}
NAMES = {'en': 'Anglais', 'fr': 'Français', 'es': 'Espagnol', 'it': 'Italien', 'de': 'Allemand', 'pt': 'Portugais'}
KOKORO = {
    'en': ('a', ['af_heart', 'af_bella', 'am_michael']),
    'fr': ('f', ['ff_siwis']),
    'es': ('e', ['ef_dora', 'em_alex']),
    'it': ('i', ['if_sara', 'im_nicola']),
    'pt': ('p', ['pf_dora', 'pm_alex']),
}
PIPER = {'de': ['de_DE-thorsten-high'], 'fr': ['fr_FR-tom-medium'], 'pt': ['pt_PT']}
rows = []


def mp3(wav, name):
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav, '-af', 'loudnorm=I=-16:TP=-1.5',
                    '-ar', '24000', '-ac', '1', '-b:a', '48k', f'{OUT}/{name}.mp3'], check=True)


os.makedirs(OUT, exist_ok=True)
for lang, (code, voices) in KOKORO.items():
    try:
        pipe = KPipeline(lang_code=code, repo_id='hexgrad/Kokoro-82M')
        for voice in voices:
            for i, text in enumerate(TEXTS[lang]):
                audio = np.concatenate([np.asarray(r.audio) for r in pipe(text, voice=voice)])
                sf.write('/tmp/a.wav', audio, 24000)
                mp3('/tmp/a.wav', f'{lang}-{voice}-{i}')
                rows.append((lang, voice, text, f'{lang}-{voice}-{i}'))
    except Exception:
        traceback.print_exc()

for lang, voices in PIPER.items():
    for n, voice in enumerate(voices):
        try:
            if not os.path.exists(f'{voice}.onnx'):
                subprocess.run(['python', '-m', 'piper.download_voices', voice], check=True)
            for i, text in enumerate(TEXTS[lang]):
                subprocess.run(['python', '-m', 'piper', '-m', f'{voice}.onnx', '-f', '/tmp/p.wav', '--', text], check=True)
                mp3('/tmp/p.wav', f'{lang}-piper{n}-{i}')
                rows.append((lang, voice, text, f'{lang}-piper{n}-{i}'))
        except Exception:
            traceback.print_exc()

html = ('<!DOCTYPE html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Essai des voix</title><style>body{font:17px/1.5 system-ui;background:#0e0e10;color:#f5f5f7;'
        'max-width:40rem;margin:auto;padding:1.5rem}h2{margin-top:2rem;color:#ff9142}'
        'h3{margin:1rem 0 .3rem;font-size:1rem}div{margin:.5rem 0}audio{width:100%}</style><h1>Essai des voix</h1>')
for lang, name in NAMES.items():
    html += f'<h2>{name}</h2>'
    last = None
    for l, voice, text, file in rows:
        if l != lang:
            continue
        if voice != last:
            html += f'<h3>{voice}</h3>'
            last = voice
        html += f'<div>{text}<audio controls preload="none" src="{file}.mp3"></audio></div>'
with open(f'{OUT}/index.html', 'w', encoding='utf-8') as f:
    f.write(html)
print(len(rows), 'extraits')
