import cv2
import numpy as np
from collections import defaultdict

"""
Cette fonction :
Charge une image depuis un chemin donné.
Vérifie qu’elle existe.
Réduit sa taille si elle dépasse 1200 px de large.
Retourne l’image prête à être utilisée.
"""
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Could not load image")

    height, width = img.shape[:2]
    if width > 1200:
        scale = 1200 / width
        img = cv2.resize(img, (1200, int(height * scale)))
    return img

"""
Cette fonction :
Convertit l’image en niveaux de gris et applique un flou pour réduire le bruit.
Améliore localement le contraste avec la méthode CLAHE.
Détecte les pièces de monnaie à l’aide de la transformée de Hough pour les cercles.
Crée pour chaque pièce détectée un masque binaire et stocke ses coordonnées et son rayon.
Dessine les cercles détectés sur une copie de l’image pour visualisation.
Retourne la liste des pièces détectées et l’image annotée.
"""
def detect_coins(img):
    output = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)

    circles = cv2.HoughCircles(
        enhanced,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=80,
        param1=100,
        param2=40,
        minRadius=40,
        maxRadius=100
    )

    detected_coins = []
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            center = (i[0], i[1])
            radius = i[2]
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(mask, center, radius, 255, -1)
            detected_coins.append({'center': center, 'radius': radius, 'mask': mask})

            # Debug drawing
            cv2.circle(output, center, radius, (0, 255, 0), 3)
            cv2.circle(output, center, 2, (0, 0, 255), 3)

    return detected_coins, output

"""
Cette fonction :
Analyse une pièce détectée pour déterminer sa valeur (en dirhams).
Convertit l’image en HSV et en niveaux de gris pour extraire les caractéristiques de couleur et de luminosité.
Mesure la teinte et la saturation au centre et sur le bord de la pièce afin de détecter la présence de couleur dorée.
Évalue également la luminosité moyenne pour distinguer les pièces argentées des dorées.
Classe la pièce selon son rayon, sa couleur et sa brillance :
- 10 DH si le bord est doré,
- 5 DH si le centre est doré,
- 2 DH ou 1 DH selon la taille et la luminosité,
- 0.5 DH pour les plus petites pièces.
Retourne la valeur estimée de la pièce.
"""

def classify_coin(img, coin_data):
    center = coin_data['center']
    radius = coin_data['radius']
    mask = coin_data['mask']

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) # HSV : facilite la détection des couleurs
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # Gray : utile pour mesurer brightness

    coin_region_hsv = hsv[mask > 0]
    #coin_region_gray = gray[mask > 0]
    if len(coin_region_hsv) == 0:
        return 1.0

    # --- Color detection ---
    center_mask = np.zeros(mask.shape, dtype=np.uint8)
    cv2.circle(center_mask, center, radius // 3, 255, -1)
    center_region = hsv[center_mask > 0]
    center_hue = np.mean(center_region[:, 0]) if len(center_region) > 0 else 0
    center_sat = np.mean(center_region[:, 1]) if len(center_region) > 0 else 0

    outer_mask = np.zeros(mask.shape, dtype=np.uint8)
    cv2.circle(outer_mask, center, radius, 255, -1)
    cv2.circle(outer_mask, center, radius - radius // 4, 0, -1)
    outer_region = hsv[outer_mask > 0]
    outer_hue = np.mean(outer_region[:, 0]) if len(outer_region) > 0 else 0
    outer_sat = np.mean(outer_region[:, 1]) if len(outer_region) > 0 else 0

    gold_center = (15 < center_hue < 70 and center_sat > 25)
    gold_border = (15 < outer_hue < 70 and outer_sat > 20)

    coin_region_gray = gray[mask > 0]
    brightness = np.mean(coin_region_gray) if len(coin_region_gray) > 0 else 0

    # --- Classification using absolute radius thresholds ---
    if radius >= 68 and gold_border:
        value = 10.0  # 10 DH
    elif gold_center and not gold_border:
        value = 5.0  # 5 DH
    elif radius < 55:
        value = 0.5  # 0.5 DH
    elif 55 <= radius < 68 and not gold_center:

        if radius >= 66 and brightness < 100:
            value = 2.0
        else:
            # Autres pièces = 1 DH
            value = 1.0
    else:
        value = 1.0  # default for other cases

    print(
        f"Coin: Radius={radius}, GoldCenter={gold_center}, GoldBorder={gold_border}, Brightness={brightness:.1f} -> Classified as {value} DH")

    return value

"""
Cette fonction :
Charge et prétraite une image contenant des pièces de monnaie.
Détecte les pièces présentes dans l’image à l’aide de la fonction detect_coins().
Classe chaque pièce selon sa valeur en utilisant classify_coin().
Calcule le montant total et le nombre de pièces par valeur.
Affiche et enregistre en mode debug les étapes de détection et de classification.
Retourne le montant total détecté et un dictionnaire contenant le nombre de pièces par valeur.
"""
def count_money(img_path, debug=False):
    img = preprocess_image(img_path)
    coins, output_img = detect_coins(img)

    if debug:
        cv2.imwrite('debug_detected_circles.jpg', output_img)
        print(f"Detected {len(coins)} coins")

    coin_values = defaultdict(int) # coin_values : dictionnaire pour compter combien de fois chaque valeur apparaît.
    total_amount = 0.0

    print("\n=== Classification Debug ===")
    for coin in coins:
        value = classify_coin(img, coin)
        coin_values[value] += 1
        total_amount += value

        if debug:
            center = coin['center']
            cv2.putText(output_img, f"{value}DH",
                        (center[0] - 30, center[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 0, 0), 2)

    if debug:
        cv2.imwrite('debug_classified_coins.jpg', output_img)

    print("\n=== Coin Count ===")
    for value in sorted(coin_values.keys(), reverse=True):
        count = coin_values[value]
        print(f"{value} DH × {count} = {value * count} DH")

    print(f"\n=== Total: {total_amount} DH ===\n")
    return total_amount, coin_values

