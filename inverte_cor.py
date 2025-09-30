import cv2
import os
from tqdm import tqdm

# Pasta com as imagens originais (fundo preto, letras brancas)
pasta_origem = r'C:\Users\windowsDownloads\Pesquisa\arquivos_captcha\imagens_processadas'

# Pasta onde serão salvas as imagens com fundo branco e letras pretas
pasta_destino = r'C:\Users\windows\Downloads\Pesquisa\nova_rede\segmentadas_invertidas'

# Cria a pasta destino se não existir
os.makedirs(pasta_destino, exist_ok=True)

# Lista todos os arquivos PNG da pasta de origem
arquivos = [f for f in os.listdir(pasta_origem) if f.endswith('.png')]

for nome_arquivo in tqdm(arquivos, desc="Invertendo cores"):
    caminho_origem = os.path.join(pasta_origem, nome_arquivo)
    caminho_destino = os.path.join(pasta_destino, nome_arquivo)

    # Carrega a imagem em escala de cinza
    img = cv2.imread(caminho_origem, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Erro ao carregar imagem: {nome_arquivo}")
        continue

    # Inverte as cores
    img_invertida = cv2.bitwise_not(img)

    # Salva na pasta destino
    cv2.imwrite(caminho_destino, img_invertida)
