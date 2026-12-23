# Verificare în PyCharm – fără reantrenare

Deschide directorul complet în PyCharm. Într-un mediu Python 3.12:

```powershell
python -m pip install -r requirements-reproduce.txt
python -m unittest discover -s tests -v
python scripturi/reproduce_manuscript.py
```

Această comandă păstrează arhivele de referință, verifică proveniența temporală, recalculează tabelele originale și cele noi și regenerează cele șase figuri. Rezultatele se scriu în directoare separate. Nu reantrenează modelele. Rularea din nou a antrenării este opțională, detaliată în README.

Arhiva este privată: înainte de publicare pe GitHub verifică drepturile de redistribuire a fișierului EirGrid și a predicțiilor cu valori observate. Nu elimina regulile .gitignore fără permisiune.
