import os
import cv2
import numpy as np

# Caminhos base
BASE_DIR = os.path.join(os.path.expanduser("~"), "Downloads", "pesquisa", "arquivos_captcha")
CAPTCHA_DIR = os.path.join(BASE_DIR, "imagens_processadas")
TEXTS_DIR = os.path.join(BASE_DIR, "txts")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

IMG_SIZE = 32
padding = 4
char_count = {}

# Processar cada CAPTCHA
for nome_img in os.listdir(CAPTCHA_DIR):
    if not nome_img.endswith(".png"):
        continue

    idx = nome_img.split("_")[1].split(".")[0]
    txt_path = os.path.join(TEXTS_DIR, f"captcha_{int(idx)+1}.txt")

    if not os.path.exists(txt_path):
        continue

    with open(txt_path, "r") as f:
        texto = f.read().strip()

    if len(texto) != 4:
        print(f"[!] Ignorado: captcha_{idx} (texto inválido: '{texto}')")
        continue

    img_path = os.path.join(CAPTCHA_DIR, nome_img)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    char_width = w // 4

    for i, char in enumerate(texto):
        x_start = max(0, i * char_width - padding)
        x_end = min(w, (i + 1) * char_width + padding)
        char_img = img[:, x_start:x_end]

        char_img = cv2.resize(char_img, (IMG_SIZE, IMG_SIZE))
        char_img = 255 - char_img  # inverter fundo/preto se necessário

        # Contador único para o caractere
        count = char_count.get(char, 0) + 1
        char_count[char] = count

        nome_final = f"char_{char}_{count:04d}.png"
        cv2.imwrite(os.path.join(DATASET_DIR, nome_final), char_img)

    print(f"[OK] Captcha {idx} → '{texto}'")

print("\n✅ Dataset gerado em:", DATASET_DIR)