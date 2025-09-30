import os
import cv2

DATASET_DIR = r'C:\Users\jonat\Downloads\Pesquisa\arquivos_captcha\dataset'

# Letras e números válidos (sem B, M, O, S, W)
letras_validas = list("ACDEFGHIJKLNPQRTUVXYZ0123456789")

total_lidas = 0
classes_detectadas = set()
arquivos_ignorados = []

for filename in os.listdir(DATASET_DIR):
    if not filename.lower().endswith(".png"):
        continue

    partes = filename.split('_')
    if len(partes) < 3:
        arquivos_ignorados.append(filename)
        continue

    letra = partes[1].upper()  # "char_A_0001.png" = "A"

    if letra not in letras_validas:
        arquivos_ignorados.append(filename)
        continue

    path = os.path.join(DATASET_DIR, filename)
    img = cv2.imread(path)

    if img is None:
        arquivos_ignorados.append(filename)
        continue

    total_lidas += 1
    classes_detectadas.add(letra)

print(f"Total de imagens válidas: {total_lidas}")
print(f"Classes detectadas: {sorted(classes_detectadas)}")
print(f"Arquivos ignorados: {len(arquivos_ignorados)}")

if arquivos_ignorados:
    print("Exemplos de arquivos ignorados:")
    print(arquivos_ignorados[:10])
