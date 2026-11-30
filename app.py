import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

# Mesma ordem usada no treino (class_names do notebook)
CLASSES = ['battery', 'biological', 'brown-glass', 'cardboard', 'clothes',
           'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass']

st.set_page_config(page_title="Classificador de Lixo", page_icon="♻️")

# cache_resource: carrega o modelo uma única vez, e não a cada clique
@st.cache_resource
def carregar_modelo():
    return keras.models.load_model("final_garbage_mobilenet.keras")

model = carregar_modelo()

st.title("♻️ Classificador de Lixo")
st.write("Envie uma foto de um objeto e o modelo diz a qual dos 12 tipos de resíduo ele pertence.")

arquivo = st.file_uploader("Escolha uma imagem", type=["jpg", "jpeg", "png", "webp"])

if arquivo is not None:
    # convert("RGB") remove o canal alfa de PNG, igual ao treino
    img = Image.open(arquivo).convert("RGB")
    st.image(img, caption="Imagem enviada", use_container_width=True)

    # Mesmo pré-processamento do treino: resize 224x224.
    # NÃO divide por 255: o Rescaling já está dentro do modelo.
    x = np.array(img.resize((224, 224)), dtype="float32")
    x = np.expand_dims(x, axis=0)               # formato (1, 224, 224, 3)

    probs = model.predict(x)[0]                 # 12 probabilidades
    top3 = np.argsort(probs)[::-1][:3]          # as 3 mais prováveis

    st.subheader(f"Predição: {CLASSES[top3[0]]} ({probs[top3[0]]:.1%})")

    if probs[top3[0]] < 0.6:
        st.warning("O modelo está pouco confiante nesta imagem. O resultado pode estar errado.")

    st.write("Outras possibilidades:")
    for i in top3[1:]:
        st.write(f"- {CLASSES[i]}: {probs[i]:.1%}")

    st.bar_chart({CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))})

st.caption("O modelo só conhece 12 categorias e foi treinado com fotos de catálogo (objeto isolado, fundo limpo).")