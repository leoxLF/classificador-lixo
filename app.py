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

# Orientações de descarte e impacto na saúde fundamentadas na legislação brasileira:
# - Lei nº 12.305/2010 (Política Nacional de Resíduos Sólidos - PNRS, Art. 33 - Logística Reversa)
# - Resolução CONAMA nº 275/2001 (Código de cores para coleta seletiva)
# - Resolução CONAMA nº 401/2008 (Pilhas e baterias portáteis)
# - RDC ANVISA nº 222/2018 (Boas práticas de gerenciamento de resíduos)
ORIENTACOES_DESCARTE = {
    "battery": {
        "titulo": "Pilhas e Baterias (Resíduo Perigoso — Logística Reversa)",
        "cor_conama": "Laranja (Resíduos perigosos — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Não descarte no lixo comum nem na coleta seletiva convencional. "
            "Isole os polos com fita adesiva e entregue em pontos de coleta específicos "
            "(farmácias, supermercados, lojas de eletrônicos ou fabricantes/importadores)."
        ),
        "relacao_saude": (
            "Contêm metais pesados (chumbo, cádmio, mercúrio) que contaminam o solo e os lençóis "
            "freáticos, causando danos neurológicos, renais e respiratórios."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 33, II) e Resolução CONAMA nº 401/2008.",
    },
    "biological": {
        "titulo": "Resíduo Orgânico / Biológico",
        "cor_conama": "Marrom (Resíduos orgânicos — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Separe dos materiais recicláveis secos. Destine à compostagem doméstica/comunitária "
            "ou acondicione em sacos bem fechados para a coleta pública regular."
        ),
        "relacao_saude": (
            "A decomposição exposta atrai vetores transmissores de doenças (ratos, baratas, moscas e mosquitos) "
            "e gera chorume que pode contaminar a água."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 36) e Resolução CONAMA nº 275/2001.",
    },
    "brown-glass": {
        "titulo": "Vidro Âmbar / Marrom (Reciclável)",
        "cor_conama": "Verde (Vidros — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Esvazie completamente, lave levemente para remover resíduos e retire tampas metálicas ou plásticas. "
            "Se estiver quebrado, embrulhe em papelão ou jornal grosso e identifique o pacote antes de destinar à coleta seletiva."
        ),
        "relacao_saude": (
            "Evita acidentes perfurocortantes graves nos trabalhadores da coleta e triagem, "
            "além de impedir o acúmulo de água parada (foco do mosquito Aedes aegypti)."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 35) e Resolução CONAMA nº 275/2001.",
    },
    "cardboard": {
        "titulo": "Papelão (Reciclável)",
        "cor_conama": "Azul (Papel e papelão — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Mantenha seco e limpo (sem gordura ou restos de alimentos), retire fitas adesivas em excesso "
            "e desmonte/dobre as caixas para reduzir volume antes de enviar à coleta seletiva ou cooperativas."
        ),
        "relacao_saude": (
            "Reduz o volume de resíduos em aterros e lixões, prevenindo a proliferação de pragas urbanas "
            "e a queima irregular que agrava doenças respiratórias."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 9º e Art. 35) e Resolução CONAMA nº 275/2001.",
    },
    "clothes": {
        "titulo": "Roupas e Têxteis (Reutilização / Economia Circular)",
        "cor_conama": "Cinza / Pontos de doação (Não reciclável convencional — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Se estiverem em bom estado, higienize e destine à doação ou brechós. "
            "Peças rasgadas ou inutilizáveis devem ser levadas a pontos de logística reversa têxtil ou ecopontos."
        ),
        "relacao_saude": (
            "Tecidos úmidos descartados irregularmente acumulam fungos, ácaros e água parada, "
            "favorecendo alergias respiratórias e criadouros de vetores."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 9º — ordem de prioridade: não geração, redução e reutilização).",
    },
    "green-glass": {
        "titulo": "Vidro Verde (Reciclável)",
        "cor_conama": "Verde (Vidros — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Esvazie, enxágue e separe das embalagens orgânicas. Caso esteja quebrado, proteja em caixa de papelão "
            "ou jornal bem fechado com aviso externo para segurança dos coletores e catadores."
        ),
        "relacao_saude": (
            "Previne cortes e infecções ocupacionais na cadeia de reciclagem e elimina recipientes abertos "
            "que acumulam água da chuva e disseminam arboviroses (dengue, zika e chikungunya)."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 35) e Resolução CONAMA nº 275/2001.",
    },
    "metal": {
        "titulo": "Metal (Reciclável)",
        "cor_conama": "Amarelo (Metais — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Lave latas e embalagens metálicas para retirar restos orgânicos, amasse se possível para economizar espaço "
            "e encaminhe à coleta seletiva ou cooperativas de catadores."
        ),
        "relacao_saude": (
            "Elimina focos de água parada em latas descartadas a céu aberto e evita ferimentos cortantes "
            "e contaminação do solo por oxidação de metais."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 33 e Art. 35) e Resolução CONAMA nº 275/2001.",
    },
    "paper": {
        "titulo": "Papel (Reciclável)",
        "cor_conama": "Azul (Papel e papelão — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Descarte seco e sem engorduramento (papéis sanitários, guardanapos sujos e papel carbono são rejeitos). "
            "Não amasse em bolinhas; mantenha as folhas planas e destinadas à coleta seletiva."
        ),
        "relacao_saude": (
            "Evita a mistura com resíduos úmidos ou sanitários, reduzindo o risco biológico na triagem manual "
            "feita por trabalhadores de cooperativas."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 35) e Resolução CONAMA nº 275/2001.",
    },
    "plastic": {
        "titulo": "Plástico (Reciclável)",
        "cor_conama": "Vermelho (Plásticos — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Esvazie completamente, retire restos de líquidos ou alimentos, amasse garrafas para reduzir volume "
            "e destine à coleta seletiva ou pontos de entrega voluntária (PEVs)."
        ),
        "relacao_saude": (
            "Impede o entupimento de bueiros e alagamentos urbanos (que propagam leptospirose), "
            "elimina criadouros de mosquitos e reduz a degradação em microplásticos na cadeia alimentar."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 33 e Art. 35) e Resolução CONAMA nº 275/2001.",
    },
    "shoes": {
        "titulo": "Calçados (Reutilização / Rejeito)",
        "cor_conama": "Cinza / Pontos de doação (Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Pares em condições de uso devem ser higienizados e doados. Calçados danificados, por misturarem "
            "borracha, cola, couro e sintéticos, devem ser enviados a programas de logística reversa de marcas ou ao lixo comum."
        ),
        "relacao_saude": (
            "Evita o descarte em terrenos baldios e córregos, onde retêm água parada e servem de abrigo "
            "para animais peçonhentos (escorpiões e aranhas) e mosquitos."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 9º e Art. 36).",
    },
    "trash": {
        "titulo": "Rejeito / Lixo Comum (Não Reciclável)",
        "cor_conama": "Cinza (Resíduo geral não reciclável ou misturado — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Acondicione em sacos resistentes e bem vedados para envio ao aterro sanitário via coleta domiciliar. "
            "Atenção: se houver materiais perfurocortantes ou resíduos de saúde (seringas, medicamentos), entregue em farmácias ou Unidades Básicas de Saúde (postos de saúde)."
        ),
        "relacao_saude": (
            "O acondicionamento fechado impede o espalhamento de patógenos, o mau cheiro e o acesso de animais "
            "e vetores urbanos, protegendo a saúde pública e dos coletores."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 3º, XV e Art. 36) e RDC ANVISA nº 222/2018 (se resíduo de saúde).",
    },
    "white-glass": {
        "titulo": "Vidro Transparente / Incolor (Reciclável)",
        "cor_conama": "Verde (Vidros — Res. CONAMA nº 275/2001)",
        "como_descartar": (
            "Lave por dentro para remover resíduos, retire tampas e envie à coleta seletiva. "
            "Se estiver estilhaçado ou quebrado, embale em garrafa PET cortada ou caixa de papelão lacrada com identificação."
        ),
        "relacao_saude": (
            "Protege a integridade física dos garis e catadores contra cortes profundos e evita o acúmulo de água "
            "limpa parada em garrafas e potes descartados."
        ),
        "base_legal": "Lei nº 12.305/2010 (PNRS, Art. 35) e Resolução CONAMA nº 275/2001.",
    },
}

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

    # --- Recomendações de descarte e saúde conforme a legislação brasileira ---
    guia = ORIENTACOES_DESCARTE[classe_top1]
    st.info(
        f"**♻️ O que fazer com este resíduo ({guia['titulo']}):**\n\n"
        f"- **Coleta seletiva:** {guia['cor_conama']}\n"
        f"- **Como descartar:** {guia['como_descartar']}\n"
        f"- **Impacto na saúde pública:** {guia['relacao_saude']}\n"
        f"- **Base legal:** {guia['base_legal']}"
    )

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