"""
Mini-Projet : Sécurisation des images 2D par tatouage numérique basé sur QIM
L2-IRS — 25/26

Système de tatouage numérique robuste basé sur la méthode QIM (Quantization Index
Modulation) avec transformation DCT 2D, sélection pseudo-aléatoire des blocs via
clé secrète, et évaluation face aux attaques (JPEG, bruit gaussien).

Usage:
    python code.py                          # test sur toutes les images du dossier
    python code.py -i image1.jpg -s 25      # image unique, step personnalisé
    python code.py -i lena_gray.tif -w watermark2.jpg -k 42 -s 30 -a jpeg
    python code.py -i lena_color.tif -s 20  # image couleur (traitement canal Y)
    python code.py --batch                  # comparaison sur toutes les images test

Dépendances :
    pip install opencv-python numpy matplotlib scikit-image scipy
"""

import numpy as np
import cv2
import random
import argparse
import time
import os
import matplotlib.pyplot as plt
from scipy.fft import dctn, idctn
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr

# ─────────────────────────────────────────────
#  Paramètres QIM / DCT
# ─────────────────────────────────────────────
BS = 8          # taille des blocs DCT (8×8 comme en JPEG)
INDX = 3        # ligne du coefficient DCT utilisé (fréquence moyenne)
INDY = 3        # colonne du coefficient DCT utilisé (fréquence moyenne)
B_CUT = 50      # marge ignorée sur chaque bord (évite les effets de bord)
WM_SIZE = (64, 64)  # taille normalisée du watermark


# ══════════════════════════════════════════════════════════════════════════════
#  GÉNÉRATION DU WATERMARK
# ══════════════════════════════════════════════════════════════════════════════

def generate_binary_watermark(width=64, height=64, seed=None):
    """Génère un watermark binaire aléatoire (0 ou 255)."""
    if seed is not None:
        np.random.seed(seed)
    return (np.random.randint(0, 2, (height, width), dtype=np.uint8) * 255)


def load_and_prepare_watermark(path, size=WM_SIZE):
    """Charge et binarise un watermark depuis un fichier."""
    wm = cv2.imread(path, 0)
    if wm is None:
        raise FileNotFoundError(f"Impossible de charger le watermark : '{path}'")
    wm = cv2.resize(wm, size, interpolation=cv2.INTER_NEAREST)
    _, wm = cv2.threshold(wm, 127, 255, cv2.THRESH_BINARY)
    return wm


# ══════════════════════════════════════════════════════════════════════════════
#  PRIMITIVES QIM — INSERTION / EXTRACTION D'UN BIT
# ══════════════════════════════════════════════════════════════════════════════

def embed_bit(val, step, bit):
    """
    QIM Odd/Even embedding.
    Quantifie 'val' sur la grille paire ou impaire selon 'bit'.
    """
    q = np.round(val / step)
    if int(q) % 2 == bit:
        return q * step
    return (q + 1) * step if val >= q * step else (q - 1) * step


def extract_bit(val, step):
    """
    QIM Odd/Even extraction.
    Renvoie la parité (0 ou 1) de l'indice de quantification.
    """
    q = np.round(val / step)
    return int(q) % 2


# ══════════════════════════════════════════════════════════════════════════════
#  INSERTION DU WATERMARK
# ══════════════════════════════════════════════════════════════════════════════

def embed_watermark(img_gray, wm, key, step):
    """
    Insère le watermark dans l'image (niveau de gris) par QIM sur les blocs DCT.

    Algorithme :
      1. Découper l'image en blocs 8×8 (hors marges b_cut).
      2. Sélectionner pseudo-aléatoirement (clé secrète) autant de blocs
         que de pixels dans le watermark.
      3. Pour chaque bloc sélectionné :
         - Calculer la DCT 2D du bloc.
         - Modifier le coefficient de fréquence moyenne DCT[INDX][INDY]
           par QIM Odd/Even selon le bit à insérer.
         - Reconstruire le bloc par IDCT.
      4. Retourner l'image tatouée.

    Args:
        img_gray : image hôte en niveaux de gris (uint8, 2D)
        wm       : watermark binaire (uint8, 2D, valeurs 0 ou 255)
        key      : graine pseudo-aléatoire (int)
        step     : pas de quantification QIM (Delta)

    Returns:
        image tatouée (uint8, même shape que img_gray)
    """
    c1, c2 = img_gray.shape
    w1, w2 = wm.shape

    # Nombre de blocs disponibles (hors marges)
    rows = (c1 - 2 * B_CUT) // BS
    cols = (c2 - 2 * B_CUT) // BS
    total_blocks = rows * cols
    blocks_needed = w1 * w2

    if total_blocks < blocks_needed:
        raise ValueError(
            f"Image trop petite : {total_blocks} blocs disponibles, "
            f"{blocks_needed} nécessaires pour le watermark {w1}×{w2}."
        )

    imf = np.float32(img_gray)
    result = imf.copy()

    # Sélection pseudo-aléatoire des blocs (clé secrète)
    random.seed(key)
    indices = random.sample(range(total_blocks), blocks_needed)

    for idx, block_num in enumerate(indices):
        bit = 1 if wm[idx // w2][idx % w2] >= 127 else 0

        # Coordonnées du bloc dans l'image
        row = (block_num // cols) * BS + B_CUT
        col = (block_num % cols) * BS + B_CUT

        block = imf[row:row + BS, col:col + BS]
        dct_block = dctn(block, norm='ortho')

        # Modification du coefficient de fréquence moyenne
        dct_block[INDX][INDY] = embed_bit(dct_block[INDX][INDY], step, bit)

        result[row:row + BS, col:col + BS] = idctn(dct_block, norm='ortho')

    return np.clip(np.round(result), 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  EXTRACTION DU WATERMARK
# ══════════════════════════════════════════════════════════════════════════════

def extract_watermark(img_gray, wm_shape, key, step):
    """
    Extrait le watermark de l'image tatouée.

    Le même générateur pseudo-aléatoire (même clé) sélectionne les mêmes
    blocs que lors de l'insertion ; la parité du coefficient DCT[INDX][INDY]
    révèle le bit embarqué.

    Args:
        img_gray : image (potentiellement attaquée) en niveaux de gris
        wm_shape : shape du watermark original (h, w)
        key      : même clé secrète qu'à l'insertion
        step     : même pas de quantification qu'à l'insertion

    Returns:
        watermark extrait (uint8, valeurs 0 ou 255)
    """
    c1, c2 = img_gray.shape
    w1, w2 = wm_shape

    rows = (c1 - 2 * B_CUT) // BS
    cols = (c2 - 2 * B_CUT) // BS
    total_blocks = rows * cols

    wm_ext = np.zeros(wm_shape, dtype=np.uint8)

    random.seed(key)
    indices = random.sample(range(total_blocks), w1 * w2)

    img_f = np.float32(img_gray)
    for idx, block_num in enumerate(indices):
        row = (block_num // cols) * BS + B_CUT
        col = (block_num % cols) * BS + B_CUT

        block = img_f[row:row + BS, col:col + BS]
        dct_block = dctn(block, norm='ortho')

        bit = extract_bit(dct_block[INDX][INDY], step)
        wm_ext[idx // w2][idx % w2] = 255 if bit == 1 else 0

    return wm_ext


# ══════════════════════════════════════════════════════════════════════════════
#  GESTION DES IMAGES COULEUR
# ══════════════════════════════════════════════════════════════════════════════

def to_gray_channel(img):
    """
    Extrait le canal luminance d'une image couleur ou retourne l'image si déjà
    en niveaux de gris.

    Pour les images couleur, la conversion YCrCb est utilisée : le watermark
    est inséré dans le canal Y (luminance) qui concentre l'information
    structurelle de l'image, assurant ainsi invisibilité et robustesse.
    """
    if img.ndim == 2:
        return img, None, None  # déjà en gris
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)
    return Y, Cr, Cb


def from_gray_channel(Y_wm, Cr, Cb):
    """Reconstruit une image couleur à partir du canal Y tatoué et des canaux Cr, Cb."""
    ycrcb_wm = cv2.merge([Y_wm, Cr, Cb])
    return cv2.cvtColor(ycrcb_wm, cv2.COLOR_YCrCb2BGR)


# ══════════════════════════════════════════════════════════════════════════════
#  MÉTRIQUES DE QUALITÉ
# ══════════════════════════════════════════════════════════════════════════════

def calc_psnr(original, watermarked):
    """
    PSNR (Peak Signal-to-Noise Ratio) en dB.
    Mesure la qualité visuelle de l'image tatouée.
    Plus le PSNR est élevé, moins le tatouage est perceptible.
    Valeur cible : > 35 dB (tatouage invisible à l'œil nu).
    """
    if original.ndim == 3:
        # Pour images couleur : PSNR global
        return skimage_psnr(original, watermarked)
    return skimage_psnr(original, watermarked)


def calc_ber(wm_orig, wm_ext):
    """
    BER (Bit Error Rate) — Taux d'erreur binaire.
    Mesure la fidélité du watermark extrait par rapport à l'original.
    BER = 0.0  → extraction parfaite.
    BER = 0.5  → extraction aléatoire (watermark détruit).
    """
    b1 = (wm_orig >= 127).astype(int)
    b2 = (wm_ext >= 127).astype(int)
    return np.sum(b1 != b2) / float(wm_orig.size)


# ══════════════════════════════════════════════════════════════════════════════
#  ATTAQUES
# ══════════════════════════════════════════════════════════════════════════════

def attack_jpeg(img, quality=50):
    """
    Attaque par compression JPEG (qualité 50).
    Simule une re-compression lossy typique des plateformes de partage.
    Fonctionne sur images couleur et niveaux de gris.
    """
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    flag = cv2.IMREAD_GRAYSCALE if img.ndim == 2 else cv2.IMREAD_COLOR
    _, encimg = cv2.imencode('.jpg', img, encode_param)
    return cv2.imdecode(encimg, flag)


def attack_gaussian(img, mean=0, sigma=10):
    """
    Attaque par bruit gaussien additif (σ=10).
    Simule une dégradation de canal ou un bruit de capteur.
    """
    noise = np.random.normal(mean, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE COMPLET SUR UNE IMAGE
# ══════════════════════════════════════════════════════════════════════════════

def process_image(img_path, wm, key, step, attack='all', verbose=True):
    """
    Pipeline complet : chargement → insertion → extraction → attaques → métriques.

    Returns:
        dict avec toutes les métriques et images intermédiaires.
    """
    # Chargement
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Image introuvable : '{img_path}'")

    # Redimensionnement standard (pour comparabilité entre images)
    # 1000×1000 garantit assez de blocs pour un watermark 64×64
    img = cv2.resize(img, (1000, 1000))
    is_color = img.ndim == 3

    # Extraction du canal de travail (luminance pour couleur)
    if is_color:
        Y, Cr, Cb = to_gray_channel(img)
    else:
        Y = img
        Cr, Cb = None, None

    # ── Insertion ──────────────────────────────────────────────────────────
    Y_wm = embed_watermark(Y, wm, key, step)

    # Reconstruction image tatouée (couleur ou gris)
    if is_color:
        img_wm = from_gray_channel(Y_wm, Cr, Cb)
    else:
        img_wm = Y_wm

    psnr = calc_psnr(img, img_wm)

    # ── Extraction sans attaque ────────────────────────────────────────────
    wm_ext = extract_watermark(Y_wm, wm.shape, key, step)
    ber_clean = calc_ber(wm, wm_ext)

    results = {
        'img_orig': img,
        'img_wm': img_wm,
        'wm_orig': wm,
        'wm_ext': wm_ext,
        'psnr': psnr,
        'ber_clean': ber_clean,
        'ber_jpeg': None,
        'ber_gauss': None,
        'wm_jpeg': None,
        'wm_gauss': None,
        'is_color': is_color,
    }

    if verbose:
        print(f"  PSNR               : {psnr:.2f} dB")
        print(f"  BER (sans attaque) : {ber_clean:.4f}")

    # ── Attaque JPEG ───────────────────────────────────────────────────────
    if attack in ('jpeg', 'all'):
        img_atk = attack_jpeg(img_wm, quality=50)
        Y_atk = to_gray_channel(img_atk)[0] if is_color else img_atk
        wm_j = extract_watermark(Y_atk, wm.shape, key, step)
        ber_j = calc_ber(wm, wm_j)
        results['ber_jpeg'] = ber_j
        results['wm_jpeg'] = wm_j
        if verbose:
            print(f"  BER (attaque JPEG) : {ber_j:.4f}")

    # ── Attaque Bruit Gaussien ─────────────────────────────────────────────
    if attack in ('gauss', 'all'):
        img_atk = attack_gaussian(img_wm)
        Y_atk = to_gray_channel(img_atk)[0] if is_color else img_atk
        wm_g = extract_watermark(Y_atk, wm.shape, key, step)
        ber_g = calc_ber(wm, wm_g)
        results['ber_gauss'] = ber_g
        results['wm_gauss'] = wm_g
        if verbose:
            print(f"  BER (bruit gauss.) : {ber_g:.4f}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def visualize_results(results, title="Résultats QIM", save_path="result_visualization.png"):
    """Affiche et sauvegarde les résultats (image originale, tatouée, watermarks)."""
    cmap_img = None if results['is_color'] else 'gray'

    def show(ax, img, label):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap='gray')
        ax.set_title(label, fontsize=9)
        ax.axis('off')

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    show(axes[0, 0], results['img_orig'],  "Image originale")
    show(axes[0, 1], results['img_wm'],    f"Image tatouée\n(PSNR: {results['psnr']:.2f} dB)")
    show(axes[0, 2], results['wm_orig'],   "Watermark original")
    show(axes[0, 3], results['wm_ext'],    f"Extrait (sans attaque)\nBER: {results['ber_clean']:.4f}")

    # Différence amplifiée pour montrer où le tatouage est inséré
    orig_y = cv2.cvtColor(results['img_orig'], cv2.COLOR_BGR2GRAY) if results['is_color'] else results['img_orig']
    wm_y   = cv2.cvtColor(results['img_wm'],   cv2.COLOR_BGR2GRAY) if results['is_color'] else results['img_wm']
    diff = np.abs(orig_y.astype(int) - wm_y.astype(int)).astype(np.uint8)
    diff_amp = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    axes[1, 0].imshow(diff_amp, cmap='hot')
    axes[1, 0].set_title("Différence amplifiée\n(zones modifiées)", fontsize=9)
    axes[1, 0].axis('off')

    if results['wm_jpeg'] is not None:
        show(axes[1, 1], results['wm_jpeg'],
             f"Extrait (attaque JPEG q=50)\nBER: {results['ber_jpeg']:.4f}")
    else:
        axes[1, 1].axis('off')

    if results['wm_gauss'] is not None:
        show(axes[1, 2], results['wm_gauss'],
             f"Extrait (bruit gaussien σ=10)\nBER: {results['ber_gauss']:.4f}")
    else:
        axes[1, 2].axis('off')

    # Légende BER
    ber_info = (
        f"Récapitulatif métriques\n\n"
        f"PSNR          : {results['psnr']:.2f} dB\n"
        f"BER (propre)  : {results['ber_clean']:.4f}\n"
    )
    if results['ber_jpeg'] is not None:
        ber_info += f"BER (JPEG)    : {results['ber_jpeg']:.4f}\n"
    if results['ber_gauss'] is not None:
        ber_info += f"BER (Gauss)   : {results['ber_gauss']:.4f}\n"

    axes[1, 3].text(0.1, 0.5, ber_info, transform=axes[1, 3].transAxes,
                    fontsize=10, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1, 3].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=120)
    print(f"  Visualisation sauvegardée : '{save_path}'")
    plt.show()


def visualize_batch(all_results, save_path="batch_comparison.png"):
    """Tableau comparatif PSNR / BER pour toutes les images testées."""
    names = list(all_results.keys())
    psnrs     = [r['psnr']      for r in all_results.values()]
    bers      = [r['ber_clean'] for r in all_results.values()]
    bers_jpeg = [r['ber_jpeg']  if r['ber_jpeg']  is not None else float('nan') for r in all_results.values()]
    bers_gauss= [r['ber_gauss'] if r['ber_gauss'] is not None else float('nan') for r in all_results.values()]

    x = np.arange(len(names))
    width = 0.22

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Comparaison multi-images — Tatouage QIM-DCT", fontsize=13, fontweight='bold')

    # PSNR
    bars = ax1.bar(x, psnrs, color='steelblue', edgecolor='black')
    ax1.axhline(35, color='red', linestyle='--', label='Seuil 35 dB (invisible)')
    ax1.set_title("PSNR (dB) — qualité visuelle")
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax1.set_ylabel("PSNR (dB)")
    ax1.legend(fontsize=8)
    for bar, v in zip(bars, psnrs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{v:.1f}", ha='center', va='bottom', fontsize=7)

    # BER
    ax2.bar(x - width, bers,       width, label='Sans attaque', color='green',   edgecolor='black')
    ax2.bar(x,          bers_jpeg,  width, label='JPEG (q=50)',  color='orange',  edgecolor='black')
    ax2.bar(x + width,  bers_gauss, width, label='Bruit Gauss',  color='crimson', edgecolor='black')
    ax2.axhline(0.1, color='gray', linestyle='--', label='BER 0.1 (acceptable)')
    ax2.set_title("BER — robustesse face aux attaques")
    ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax2.set_ylabel("BER")
    ax2.set_ylim(0, 0.6)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=120)
    print(f"\nGraphique comparatif sauvegardé : '{save_path}'")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
#  MODE BATCH — test sur toutes les images du projet
# ══════════════════════════════════════════════════════════════════════════════

TEST_IMAGES = [
    'lena_gray.tif', 'lena_color.tif',
    'mandril_gray.tif', 'mandril_color.tif',
    'peppers_gray.tif', 'peppers_color.tif',
    'image1.jpg',
]


def run_batch(wm, key, step):
    """Lance le pipeline sur toutes les images de test disponibles."""
    print("\n" + "═" * 60)
    print("  MODE BATCH — Test multi-images")
    print("═" * 60)

    all_results = {}
    for img_path in TEST_IMAGES:
        if not os.path.exists(img_path):
            continue
        name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"\n▶ {name}")
        try:
            res = process_image(img_path, wm, key, step, attack='all', verbose=True)
            all_results[name] = res
            # Sauvegarde individuelle
            cv2.imwrite(f"wm_{name}.png", res['img_wm'])
        except Exception as e:
            print(f"  ⚠ Erreur : {e}")

    if all_results:
        # Tableau récapitulatif texte
        print("\n" + "─" * 68)
        print(f"  {'Image':<22} {'PSNR':>8} {'BER':>8} {'BER-JPEG':>10} {'BER-Gauss':>10}")
        print("─" * 68)
        for name, r in all_results.items():
            bj = f"{r['ber_jpeg']:.4f}"  if r['ber_jpeg']  is not None else "  —   "
            bg = f"{r['ber_gauss']:.4f}" if r['ber_gauss'] is not None else "  —   "
            print(f"  {name:<22} {r['psnr']:>8.2f} {r['ber_clean']:>8.4f} {bj:>10} {bg:>10}")
        print("─" * 68)

        visualize_batch(all_results)

    return all_results


# ══════════════════════════════════════════════════════════════════════════════
#  POINT D'ENTRÉE CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Mini-Projet L2-IRS — Tatouage numérique QIM-DCT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('-i', '--image',  type=str, default='image1.jpg',
                        help='Image hôte (gris ou couleur)')
    parser.add_argument('-w', '--watermark', type=str,
                        help='Chemin vers le watermark (optionnel)')
    parser.add_argument('-g', '--generate-watermark', action='store_true',
                        help='Générer un watermark binaire aléatoire')
    parser.add_argument('-k', '--key',  type=int,   default=50,
                        help='Clé secrète pseudo-aléatoire (défaut: 50)')
    parser.add_argument('-s', '--step', type=float, default=25.0,
                        help='Pas de quantification QIM Delta (défaut: 25.0)')
    parser.add_argument('-a', '--attack',
                        choices=['jpeg', 'gauss', 'all', 'none'],
                        default='all',
                        help='Attaque à simuler (défaut: all)')
    parser.add_argument('--batch', action='store_true',
                        help='Mode batch : tester toutes les images du projet')
    parser.add_argument('--no-display', action='store_true',
                        help='Ne pas afficher les graphiques (utile en CI/serveur)')

    args = parser.parse_args()

    np.random.seed(args.key)
    random.seed(args.key)

    t0 = time.time()

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  Mini-Projet L2-IRS — Tatouage QIM-DCT                  ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  Clé secrète : {args.key}   |   Pas QIM (Δ) : {args.step}")
    print(f"  Coefficient DCT utilisé : DCT[{INDX}][{INDY}] (fréquence moyenne)")

    # ── Préparation du watermark ───────────────────────────────────────────
    if args.generate_watermark:
        wm = generate_binary_watermark(seed=args.key)
        cv2.imwrite('generated_watermark.png', wm)
        print("\n  Watermark binaire aléatoire généré : 'generated_watermark.png'")
    elif args.watermark:
        wm = load_and_prepare_watermark(args.watermark)
        print(f"\n  Watermark chargé : '{args.watermark}'")
    else:
        # Watermark par défaut
        default_wm = 'watermark2.jpg'
        if os.path.exists(default_wm):
            wm = load_and_prepare_watermark(default_wm)
            print(f"\n  Watermark par défaut chargé : '{default_wm}'")
        else:
            wm = generate_binary_watermark(seed=args.key)
            print("\n  Watermark aléatoire généré (watermark2.jpg introuvable)")

    print(f"  Taille watermark : {wm.shape[1]}×{wm.shape[0]} pixels")

    # ── Mode batch ────────────────────────────────────────────────────────
    if args.batch:
        run_batch(wm, args.key, args.step)
        print(f"\n  Temps total : {time.time() - t0:.2f} s")
        return

    # ── Mode image unique ─────────────────────────────────────────────────
    print(f"\n  Image hôte : '{args.image}'")
    print("\n" + "─" * 50)

    try:
        results = process_image(
            args.image, wm, args.key, args.step,
            attack=args.attack, verbose=True
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"\n  ✗ Erreur : {e}")
        return

    # Sauvegarde des images résultantes
    cv2.imwrite("Watermarked_Image.png", results['img_wm'])
    cv2.imwrite("Extracted_Watermark.png", results['wm_ext'])
    if results['wm_jpeg']  is not None: cv2.imwrite("Extracted_JPEG.png",  results['wm_jpeg'])
    if results['wm_gauss'] is not None: cv2.imwrite("Extracted_Gauss.png", results['wm_gauss'])

    print(f"\n  Temps total : {time.time() - t0:.2f} s")
    print("─" * 50)

    # Visualisation
    if not args.no_display:
        img_name = os.path.splitext(os.path.basename(args.image))[0]
        visualize_results(results,
                          title=f"Tatouage QIM-DCT — {img_name}  (Δ={args.step}, clé={args.key})",
                          save_path="result_visualization.png")
    else:
        print("  (affichage désactivé — résultats sauvegardés)")


if __name__ == "__main__":
    main()