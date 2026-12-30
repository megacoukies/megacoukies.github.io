"""Enregistre les cartes de CardCraft : python outils/voix.py <langue>

Un fichier par texte : voix/<langue>/<empreinte>.mp3. L'empreinte (FNV-1a 64
bits du texte de la carte) est calculée de la même façon dans l'app. Les
fichiers déjà présents ne sont pas refaits.
"""
import json, os, re, subprocess, sys, traceback, wave

import numpy as np

KOKORO = {'en': ('a', 'af_heart'), 'fr': ('f', 'ff_siwis'), 'es': ('e', 'ef_dora'), 'it': ('i', 'if_sara')}
PIPER = {'de': 'de_DE-thorsten-high', 'pt': 'pt_PT'}
ABBREVIATIONS = {
    'en': {'sb': 'somebody', 'sth': 'something'},
    'fr': {'qqn': "quelqu'un", 'qqch': 'quelque chose', 'qch': 'quelque chose'},
    'es': {'algn': 'alguien'},
    'de': {'jdn': 'jemanden', 'jdm': 'jemandem', 'etw': 'etwas'},
    'it': {'qlcu': 'qualcuno', 'qlco': 'qualcosa', 'qlc': 'qualcosa'},
    'pt': {'alg': 'alguém'},
}
# Terminaisons de genre : « voluntario/a » se lit « voluntario ».
ENDINGS = r'-?(?:e|a|o|as|os|es|ne|le|se|ve|te|he|euse|trice|rice|ice|ère|ière|ive|ienne|enne|elle|esse|ora|tora|dora|triz|essa|esa|isa|ina|in|innen)'


def fingerprint(text):
    h = 0xcbf29ce484222325
    for b in text.encode('utf-8'):
        h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return f'{h:016x}'


def spoken(text, lang):
    s = re.sub(r'\s*\([^)]*\)', ' ', text)
    s = re.sub(r'(\w{3,})/' + ENDINGS + r'(?!\w)', r'\1', s)
    s = re.sub(r'\s*[/–]\s*', ', ', s)
    s = s.replace('…', '')
    for short, full in ABBREVIATIONS[lang].items():
        s = re.sub(rf'\b{short}\b\.?', full, s)
    s = re.sub(r'\s+', ' ', s).strip(' ,')
    return s if re.search(r'\w', s) else text


def main(lang, texts=None):
    if texts is None:
        with open('outils/textes.json', encoding='utf-8') as f:
            texts = json.load(f)[lang]
    out = f'voix/{lang}'
    os.makedirs(out, exist_ok=True)
    names = {t: fingerprint(t) for t in texts}
    assert len(set(names.values())) == len(texts), 'collision'
    todo = [t for t in texts if not os.path.exists(f'{out}/{names[t]}.mp3')]
    print(lang, len(texts), 'textes,', len(todo), 'à faire', flush=True)

    if lang in KOKORO:
        import soundfile as sf
        from kokoro import KPipeline
        code, voice = KOKORO[lang]
        pipe = KPipeline(lang_code=code, repo_id='hexgrad/Kokoro-82M')

        def record(s):
            sf.write('/tmp/a.wav', np.concatenate([np.asarray(r.audio) for r in pipe(s, voice=voice)]), 24000)
    else:
        from piper import PiperVoice
        model = PIPER[lang]
        if not os.path.exists(f'{model}.onnx'):
            subprocess.run([sys.executable, '-m', 'piper.download_voices', model], check=True)
        voice = PiperVoice.load(f'{model}.onnx')

        def record(s):
            with wave.open('/tmp/a.wav', 'wb') as w:
                voice.synthesize_wav(s, w)

    failed = []
    for i, text in enumerate(todo):
        try:
            record(spoken(text, lang))
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', '/tmp/a.wav', '-af', 'loudnorm=I=-16:TP=-1.5',
                            '-ar', '24000', '-ac', '1', '-b:a', '40k', '-map_metadata', '-1', '/tmp/a.mp3'], check=True)
            assert os.path.getsize('/tmp/a.mp3') > 1500, 'son vide'
            os.replace('/tmp/a.mp3', f'{out}/{names[text]}.mp3') if os.stat('/tmp').st_dev == os.stat(out).st_dev \
                else subprocess.run(['mv', '/tmp/a.mp3', f'{out}/{names[text]}.mp3'], check=True)
        except Exception as e:
            failed.append(text)
            if len(failed) <= 5:
                traceback.print_exc()
        if i % 500 == 0:
            print(i, '/', len(todo), flush=True)
    print('Terminé.', len(failed), 'échecs :', failed[:30])


if __name__ == '__main__':
    main(sys.argv[1])
