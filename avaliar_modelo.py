import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# CONFIGURAÇÕES
PASTA_CAPTCHAS = r'C:\Users\jonat\Downloads\Pesquisa\nova_rede\segmentadas_invertidas'
ARQUIVO_RESPOSTAS = r'C:\Users\jonat\Downloads\Pesquisa\nova_rede\respostas.txt'
MODELO_PATH = r'C:\Users\jonat\Downloads\Pesquisa\nova_rede\model.h5'
CAMINHO_ERROS = r'C:\Users\jonat\Downloads\Pesquisa\nova_rede\erros_do_modelo.txt'
IMG_ALTURA, IMG_LARGURA = 28, 28

erros = []
# MAPEAMENTO DE CLASSES
CLASSES = sorted([
    '2', '3', '4', '6', '7', '8', '9',
    'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
    'J', 'K', 'L', 'N', 'P', 'Q', 'R', 'T',
    'U', 'V', 'X', 'Y', 'Z'
])
indice_para_classe = {i: c for i, c in enumerate(CLASSES)}

# MAPEAMENTO DE CONFUSÕES VISUAIS
mapeamento_visual = {
    'B': '8',
    'O': '0'
}

# FUNÇÃO PARA SEGMENTAR UMA IMAGEM EM 4 LETRAS
def segmentar_imagem(img):
    altura, largura = img.shape[:2]
    largura_letra = largura // 4
    letras = []
    for i in range(4):
        recorte = img[:, i*largura_letra:(i+1)*largura_letra]
        recorte = cv2.resize(recorte, (IMG_LARGURA, IMG_ALTURA))
        recorte = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
        recorte = recorte.astype('float32') / 255.0
        recorte = np.expand_dims(recorte, axis=-1)
        letras.append(recorte)
    return np.array(letras)

# LER ARQUIVO DE RESPOSTAS
respostas = {}
with open(ARQUIVO_RESPOSTAS, 'r') as f:
    for linha in f:
        nome, texto = linha.strip().split()
        respostas[nome] = texto

# CARREGAR MODELO
modelo = load_model(MODELO_PATH)

# AVALIAÇÃO
acertos = 0
total = 0

for nome_arquivo in os.listdir(PASTA_CAPTCHAS):
    if not nome_arquivo.endswith('.png'):
        continue

    nome_base = os.path.splitext(nome_arquivo)[0]
    if nome_base not in respostas:
        continue

    img_path = os.path.join(PASTA_CAPTCHAS, nome_arquivo)
    imagem = cv2.imread(img_path)
    letras = segmentar_imagem(imagem)

    preds = modelo.predict(letras, verbose=0)
    texto_previsto = ''.join([
        mapeamento_visual.get(indice_para_classe[np.argmax(p)], indice_para_classe[np.argmax(p)])
        for p in preds
    ])

    texto_esperado = respostas[nome_base]

    print(f'{nome_base}: Esperado={texto_esperado} | Resultado={texto_previsto}')
    if texto_previsto != texto_esperado:
        erros.append(f'{nome_base}.png → Esperado: {texto_esperado} | Resultado: {texto_previsto}')
    else:
        acertos += 1
    total += 1

# RESULTADO FINAL
print(f'\nAcurácia: {acertos}/{total} = {acertos / total * 100:.2f}%')

# SALVAR ERROS EM ARQUIVO
if erros:
    with open(CAMINHO_ERROS, 'w', encoding='utf-8') as f:
        for linha in erros:
            f.write(linha + '\n')
    print(f'\n{len(erros)} erros salvos em: {CAMINHO_ERROS}')
else:
    print('\nNenhum erro encontrado.')
