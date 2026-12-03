# Compression Studio

![Aperçu de Compression Studio](apercu.png)

Application web pour **comparer des techniques de compression** sur du texte, des images et de l'audio.
Tout le code (serveur et interface) est dans un seul fichier : `app.py`.

## Fonctionnalités

| Type  | Techniques                                  | Mesures affichées         |
|-------|---------------------------------------------|---------------------------|
| Texte | Zstandard, Zlib, Lzip (LZMA)                | Intégrité (sans perte)    |
| Image | AVIF, DjVu simplifié, VP8 (WebP)            | SSIM, MSE, PSNR           |
| Audio | WMA, DTS, E-AC-3                            | MSE, MAE, PSNR            |

Pour chaque technique :
- cadres d'entrée (texte, image, audio) et de sortie (résultat compressé) ;
- taille avant, taille après, rapport et **temps de compression** ;
- barre de chargement de 0 à 100 % et barre de **réduction de taille** de 0 à 100 % ;
- réglage du niveau `n`, avec un maximum propre à chaque technique ;
- option **niveaux de gris** pour les images ;
- bouton **Enregistrer en .bin** pour sauvegarder le fichier compressé.

## Le niveau n

- **Texte** : n grand = compression plus forte (Zstandard 1–22, Zlib 1–9, Lzip 1–10).
- **Image et audio** : n grand = meilleure qualité, donc fichier plus gros
  (AVIF 63, DjVu 60, VP8 91, WMA 9, DTS 7, E-AC-3 19).

## Installation

Prérequis : Python 3.9 ou plus récent.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

L'application s'ouvre sur http://127.0.0.1:8000

FFmpeg (nécessaire à WMA, DTS et E-AC-3) est fourni par le paquet `imageio-ffmpeg`.
Si FFmpeg est déjà installé sur votre système, il est utilisé en priorité.

## Précisions techniques

- **Lzip** utilise l'algorithme LZMA (module `lzma` de Python), pas le format `.lz` exact.
- **VP8** : compression image avec perte via WebP, qui est basé sur VP8.
- **DjVu simplifié** : algorithme écrit dans `app.py` (numpy + LZMA), inspiré du principe
  des couches de DjVu (fond réduit + masque + détails). Ce n'est **pas** le format `.djvu` officiel.
- **DTS** est un encodeur expérimental de FFmpeg. Il ne descend pas sous 320 kb/s en stéréo :
  avec un audio déjà léger (MP3 par exemple), le fichier peut être plus gros que l'original.
- Les métriques audio comparent le son décodé à l'original (stéréo 16 bits),
  après compensation du retard de l'encodeur.

## Technologies

Python, FastAPI, Uvicorn, NumPy, Pillow, scikit-image, zstandard, FFmpeg (via imageio-ffmpeg),
HTML/CSS/JavaScript.

## Licence

À compléter (par exemple MIT).
