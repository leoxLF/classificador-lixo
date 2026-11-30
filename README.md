# ♻️ Classificador de Lixo com Redes Neurais

Aplicação web que recebe a foto de um objeto e identifica a qual dos **12 tipos de resíduo** ele pertence, usando uma rede neural convolucional com transfer learning (MobileNetV2), publicada com Streamlit.

**Demo online:** https://classificador-lixo.streamlit.app/

## Classes reconhecidas

`battery` · `biological` · `brown-glass` · `cardboard` · `clothes` · `green-glass` · `metal` · `paper` · `plastic` · `shoes` · `trash` · `white-glass`

## Dataset

[Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification), de Mostafa Abla, no Kaggle.

- 15.515 imagens coloridas (JPG) em 12 classes.
- Dataset desbalanceado: `clothes` tem 5.325 imagens e `brown-glass` apenas 607 (razão de cerca de 8,8×).
- As imagens são, em geral, fotos de catálogo (objeto isolado, fundo limpo).

## Metodologia

| Etapa | Detalhe |
|---|---|
| Divisão | 80% treino (12.412) / 20% teste (3.103), `random_state=42` |
| Pré-processamento | Redimensionamento para 224×224, RGB |
| Modelo | MobileNetV2 pré-treinada no ImageNet, com o corpo congelado |
| Camadas novas | `GlobalAveragePooling2D` → `Dropout(0.25)` → `Dense(12, softmax)` |
| Normalização | Camada `Rescaling` dentro do modelo (pixels de 0–255 para −1 a 1) |
| Otimizador | Adam, taxa de aprendizado 0,001 |
| Treino | 5 épocas, batch size 32 |

## Resultados

Avaliação no conjunto de teste (3.103 imagens que o modelo não viu no treino):

| Métrica | MobileNetV2 |
|---|---|
| Acurácia | **94,7%** |
| Perda (loss) | 0,176 |
| F1-score (macro) | 0,92 |
| Cohen Kappa | 0,933 |
| AUC-ROC (média) | 0,997 |

### Pontos fortes e fracos

- **Melhores classes (F1 ≥ 0,95):** `clothes`, `shoes`, `battery`, `biological`, `trash`.
- **Classes mais difíceis:** `white-glass` (F1 0,80), `plastic` (0,82) e `metal` (0,83). São materiais transparentes ou brilhantes, e o modelo os confunde entre si. `cardboard` e `paper` também se confundem ocasionalmente.

## Como rodar localmente

Requisitos: Python 3.11.

```bash
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux

# 2. Instalar as dependências
pip install -r requirements.txt

# 3. Rodar o app
streamlit run app.py
```

O app abre em `http://localhost:8501`.

## Estrutura do projeto

```
├── app.py                           # aplicação Streamlit
├── final_garbage_mobilenet.keras    # modelo treinado
├── requirements.txt                 # dependências
└── README.md
```

## Como usar o app

1. Clique em **Browse files** e envie uma imagem (JPG, PNG ou WebP).
2. O app mostra a classe prevista, a confiança e as outras possibilidades mais prováveis.
3. Se a confiança for menor que 60%, o app exibe um aviso de resultado incerto.

## Limitações

- O modelo só conhece as **12 categorias** acima. Para qualquer outra coisa (uma pessoa, um animal), ele ainda escolhe uma das 12.
- Foi treinado com **fotos de catálogo**. Em fotos reais, com fundo bagunçado, várias peças juntas ou pouca luz, o desempenho tende a ser menor.
- O ajuste de hiperparâmetros não foi feito com um conjunto de validação separado: o conjunto de teste foi usado para acompanhar as curvas de treino, então os números acima podem ser levemente otimistas.

## Possíveis melhorias

- Ajuste fino (fine-tuning) das últimas camadas da MobileNetV2 com taxa de aprendizado baixa.
- Data augmentation (espelhamento, rotação, zoom).
- Conjunto de validação separado e `class_weight` para as classes menores.
- Testar redes maiores (ResNet50V2, EfficientNet) e comparar.

## Tecnologias

Python · TensorFlow/Keras · Streamlit · scikit-learn · Pillow · NumPy

## Referências

- Madhavi, B. et al. *SwinConvNeXt: a fused deep learning architecture for real-time garbage image classification*. Scientific Reports 15, 7995 (2025). https://doi.org/10.1038/s41598-025-91302-7
- Sandler, M. et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR (2018).
