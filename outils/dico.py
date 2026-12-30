"""Dictionnaire pour les cartes créées par les utilisateurs de CardCraft :
python outils/dico.py <langue>

Enregistre les mots les plus courants (liste wordfreq, en minuscules) avec la
même voix et les mêmes noms de fichiers que voix.py.
"""
import re, sys

from wordfreq import top_n_list

import voix

COUNT = 12000

lang = sys.argv[1]
words = [w for w in top_n_list(lang, COUNT * 2) if re.fullmatch(r"[^\W\d_]+(?:['-][^\W\d_]+)*", w)]
voix.main(lang, words[:COUNT])
