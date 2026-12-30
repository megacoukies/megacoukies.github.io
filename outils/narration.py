"""Narration des vidéos : un mp3 par vidéo et par voix, avec le moment de chaque mot."""
import json, os, re, subprocess, sys, unicodedata
import numpy as np, soundfile as sf
from supertonic import TTS
from faster_whisper import WhisperModel

RATE, OUT = 44100, '/tmp/narration'
os.makedirs(OUT, exist_ok=True)
tts, whisper = TTS(auto_download=True), WhisperModel('small', compute_type='int8')
SAY = {'CardCraft': 'Card Craft', 'QR code': 'Q R code', 'A1': 'A un', 'C2': 'C deux'}


def plain(s):
    s = unicodedata.normalize('NFD', s.lower())
    return re.sub(r'[^a-z0-9]', '', ''.join(c for c in s if not unicodedata.combining(c)))


def say(text, lang, voice):
    if lang == 'fr':
        for a, b in SAY.items():
            text = text.replace(a, b)
    best = None
    for _ in range(3):
        wav, _d = tts.synthesize(text=text, lang=lang, voice_style=tts.get_voice_style(voice_name=voice), total_steps=16, speed=.98 if lang == 'fr' else .9)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        loud = np.flatnonzero(np.abs(wav) > 0.01)
        wav = wav[max(0, loud[0] - 900):loud[-1] + 2600]
        sf.write('/tmp/s.wav', wav, RATE)
        words = [w for p in whisper.transcribe('/tmp/s.wav', language=lang, word_timestamps=True, beam_size=5)[0] for w in p.words]
        heard = ''.join(w.word for w in words)
        a, b = plain(text), plain(heard)
        import difflib
        score = difflib.SequenceMatcher(None, a, b).ratio()
        if best is None or score > best[0]:
            best = (score, wav, [[w.word.strip(), round(w.start, 3), round(w.end, 3)] for w in words])
        if score > .93:
            break
    return best


with open('outils/narration.json', encoding='utf-8') as f:
    videos = json.load(f)
VOICE, PART = sys.argv[1], int(sys.argv[2])
videos = videos[PART::5]
for voice in (VOICE,):
    for v in videos:
        t, parts, scenes = 0.12, [np.zeros(int(.12 * RATE), np.float32)], []
        for sc in v['scenes']:
            segs = []
            for s in sc['segs']:
                if 'p' in s:
                    n = int(s['p'] * RATE)
                    parts.append(np.zeros(n, np.float32)); segs.append({'p': s['p'], 'a': round(t, 3), 'b': round(t + n / RATE, 3)}); t += n / RATE
                    continue
                score, wav, words = say(s['t'], s['l'], voice)
                wav = wav / max(.02, np.sqrt((wav ** 2).mean())) * .09
                gap = np.zeros(int(.2 * RATE), np.float32)
                segs.append({**s, 'a': round(t, 3), 'b': round(t + len(wav) / RATE, 3), 'score': round(score, 2), 'heard': ' '.join(w[0] for w in words), 'w': [[w, round(a + t, 3), round(b + t, 3)] for w, a, b in words]})
                parts += [wav, gap]; t += (len(wav) + len(gap)) / RATE
            scenes.append({'v': sc['v'], 'segs': segs})
        name = f"{v['id']}-{voice}"
        sf.write('/tmp/v.wav', np.clip(np.concatenate(parts), -1, 1), RATE)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', '/tmp/v.wav', '-b:a', '160k', f'{OUT}/{name}.mp3'], check=True)
        with open(f'{OUT}/{name}.json', 'w', encoding='utf-8') as f:
            json.dump({'id': v['id'], 'dur': round(t, 3), 'scenes': scenes}, f, ensure_ascii=False)
        print(name, round(t, 1), [(s['t'], s['heard'], s['score']) for c in scenes for s in c['segs'] if s.get('score', 1) < .85], flush=True)
