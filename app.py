import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

# Mesma ordem usada no treino (class_names do notebook)
CLASSES = ['battery', 'biological', 'brown-glass', 'cardboard', 'clothes',
           'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass']

DB_PATH = "historico_predicoes.db"

st.set_page_config(page_title="Classificador de Lixo", page_icon="♻️")


# --- Funções do Banco de Dados SQLite ---
def inicializar_banco():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interacoes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                data_hora TEXT NOT NULL,
                nome_arquivo TEXT NOT NULL,
                classe_prevista TEXT NOT NULL,
                confianca REAL NOT NULL,
                segunda_opcao TEXT NOT NULL
            )
        """)


def salvar_interacao(nome_arquivo: str, classe_prevista: str, confianca: float, segunda_opcao: str):
    fuso_br = timezone(timedelta(hours=-3))
    agora = datetime.now(fuso_br).strftime("%d/%m/%Y %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO interacoes (data_hora, nome_arquivo, classe_prevista, confianca, segunda_opcao)
            VALUES (?, ?, ?, ?, ?)
            """,
            (agora, nome_arquivo, classe_prevista, round(confianca * 100, 2), segunda_opcao),
        )


def carregar_historico(limite: int = 20):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            SELECT id, data_hora, nome_arquivo, classe_prevista, confianca, segunda_opcao
            FROM interacoes
            ORDER BY id DESC
            LIMIT ?
            """,
            (limite,),
        )
        colunas = ["ID", "Data/Hora", "Arquivo", "Classe Prevista", "Confiança (%)", "2ª Opção"]
        return [dict(zip(colunas, linha)) for linha in cursor.fetchall()]


inicializar_banco()


# cache_resource: carrega o modelo uma única vez, e não a cada clique
@st.cache_resource
def carregar_modelo():
    return keras.models.load_model("final_garbage_mobilenet.keras")


model = carregar_modelo()

st.title("♻️ Classificador de Lixo")
st.write("Envie uma foto de um objeto e o modelo diz a qual dos 12 tipos de resíduo ele pertence.")

arquivo = st.file_uploader("Escolha uma imagem", type=["jpg", "jpeg", "png", "webp"])

if arquivo is not None:
    bytes_img = arquivo.getvalue()
    hash_img = hashlib.md5(bytes_img).hexdigest()

    # convert("RGB") remove o canal alfa de PNG, igual ao treino
    img = Image.open(arquivo).convert("RGB")
    st.image(img, caption="Imagem enviada", use_container_width=True)

    # Mesmo pré-processamento do treino: resize 224x224.
    # NÃO divide por 255: o Rescaling já está dentro do modelo.
    x = np.array(img.resize((224, 224)), dtype="float32")
    x = np.expand_dims(x, axis=0)               # formato (1, 224, 224, 3)

    probs = model.predict(x)[0]                 # 12 probabilidades
    top3 = np.argsort(probs)[::-1][:3]          # as 3 mais prováveis

    classe_top1 = CLASSES[top3[0]]
    conf_top1 = float(probs[top3[0]])
    classe_top2 = f"{CLASSES[top3[1]]} ({probs[top3[1]]:.1%})"

    # Salva no SQLite apenas uma vez por imagem enviada (evita duplicatas ao interagir na tela)
    if st.session_state.get("ultimo_hash") != hash_img:
        salvar_interacao(arquivo.name, classe_top1, conf_top1, classe_top2)
        st.session_state["ultimo_hash"] = hash_img

    st.subheader(f"Predição: {classe_top1} ({conf_top1:.1%})")

    if conf_top1 < 0.6:
        st.warning("O modelo está pouco confiante nesta imagem. O resultado pode estar errado.")

    st.write("Outras possibilidades:")
    for i in top3[1:]:
        st.write(f"- {CLASSES[i]}: {probs[i]:.1%}")

    st.bar_chart({CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))})

st.caption("O modelo só conhece 12 categorias e foi treinado com fotos de catálogo (objeto isolado, fundo limpo).")

# --- Exibição do Banco de Dados SQLite na interface ---
st.divider()
st.subheader("🗄️ Histórico de Classificações (Banco SQLite)")

historico = carregar_historico()
if historico:
    st.dataframe(historico, use_container_width=True, hide_index=True)
    with open(DB_PATH, "rb") as db_file:
        st.download_button(
            label="📥 Baixar arquivo SQLite (.db)",
            data=db_file,
            file_name=DB_PATH,
            mime="application/octet-stream",
        )
else:
    st.info("Nenhuma classificação registrada no banco de dados ainda. Envie uma imagem acima para testar.")