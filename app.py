"""
Dashboard interativo - Simulador SEIR para Influenza A (H1N1)pdm09.

Executar (na pasta do projeto):
    pip install streamlit
    streamlit run app.py

Usa os arquivos gerados pelos Passos 1 e 2 (se existirem):
    data/curva_real_h1n1.csv
    resultados/parametros_calibrados.json
    resultados/ajuste_seir.csv
Sem eles, o app funciona com valores padrão, sem a curva real.
"""
from __future__ import annotations

import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from calibracao_robusta import CSV_PADRAO, SAIDA_DIR, carregar_serie
from modelo_seir import simular_cenario

# Valores usados se os arquivos de resultados não existirem
PADRAO = {"beta": 0.3934, "N_ef": 11974.0, "E0": 10.56,
          "latencia": 2.0, "infeccioso": 3.0, "R0_analitico": 1.24,
          "inicio": "2019-03-14"}

COR_REAL = "#7ea8f8"
COR_MODELO = "#1f4e9c"
COR_BASE = "#888888"


# ---------------------------------------------------------------------------
# Carregamento de dados e presets
# ---------------------------------------------------------------------------
@st.cache_data
def carregar_configuracao() -> dict:
    """Lê os resultados dos Passos 1 e 2, com valores padrão como reserva."""
    cfg = dict(PADRAO)
    f_json = SAIDA_DIR / "parametros_calibrados.json"
    if f_json.exists():
        with open(f_json, encoding="utf-8") as f:
            p = json.load(f)
        cfg.update(latencia=p["latencia"], infeccioso=p["infeccioso"],
                   R0_analitico=p["R0"], inicio=p["inicio_crescimento"])
    f_csv = SAIDA_DIR / "ajuste_seir.csv"
    if f_csv.exists():
        df = pd.read_csv(f_csv)
        linha = df[df["cenario"] == "ajuste_completo"]
        if not linha.empty:
            cfg.update(beta=float(linha["beta"].iloc[0]),
                       N_ef=float(linha["N_ef"].iloc[0]),
                       E0=float(linha["E0"].iloc[0]))
    return cfg


@st.cache_data
def carregar_curva_real():
    if not CSV_PADRAO.exists():
        return None
    return carregar_serie(CSV_PADRAO)


@st.cache_data
def simular_em_cache(beta, sigma, gamma, N, E0, dias, imunidade, reducao, dia_interv):
    return simular_cenario(beta, sigma, gamma, N, E0, dias, imunidade, reducao, dia_interv)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def _formatar_eixo_data(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
    ax.grid(True, ls="--", alpha=0.4)


def figura_incidencia(datas, cen, base, real, rotulo_cenario, dia_interv):
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=110)
    if real is not None:
        ax.bar(real["data"], real["casos_diarios"], width=1.0, color=COR_REAL,
               alpha=0.55, label="Casos reais (SIVEP-Gripe)")
    if base is not None:
        ax.plot(datas, base["incidencia"], color=COR_BASE, ls="--", lw=2,
                label="Cenário base (sem intervenção/imunidade)")
    ax.plot(datas, cen["incidencia"], color=COR_MODELO, lw=2.8, label=rotulo_cenario)
    if dia_interv is not None:
        ax.axvline(datas[dia_interv], color="#d9381e", ls=":", lw=1.8, label="Início da intervenção")
    ax.set_xlim(datas[0], datas[-1])
    ax.set_ylabel("Casos confirmados por dia")
    ax.set_xlabel("Data de início dos sintomas")
    ax.legend(loc="upper right", fontsize=8)
    _formatar_eixo_data(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def figura_compartimentos(datas, cen, N):
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=110)
    for col, cor, nome in (("S", "#2a9d8f", "Suscetíveis (S)"), ("E", "#e9c46a", "Expostos (E)"),
                           ("I", "#e76f51", "Infecciosos (I)"), ("R", "#264653", "Recuperados (R)")):
        ax.plot(datas, 100 * cen[col] / N, lw=2.2, color=cor, label=nome)
    ax.set_ylabel("% da população efetiva")
    ax.set_xlabel("Data")
    ax.set_xlim(datas[0], datas[-1])
    ax.legend(loc="center right", fontsize=8)
    _formatar_eixo_data(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def figura_rt(datas, cen):
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=110)
    ax.plot(datas, cen["Rt"], color="#6a4c93", lw=2.4)
    ax.axhline(1.0, color="gray", ls=":")
    ax.set_ylabel("$R_t$")
    ax.set_xlim(datas[0], datas[-1])
    _formatar_eixo_data(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Simulador SEIR - H1N1", page_icon="🦠", layout="wide")
    cfg = carregar_configuracao()
    real_completo = carregar_curva_real()
    gamma_ajuste = 1.0 / cfg["infeccioso"]

    st.title("🦠 Simulador SEIR — Influenza A (H1N1)pdm09")
    st.caption("Projeto de pesquisa UFRPE · Elementos de Epidemiologia Computacional · "
               "Dados: SIVEP-Gripe (OpenDataSUS), 2019")

    # ---------------- Barra lateral ----------------
    sb = st.sidebar
    sb.header("Parâmetros")
    presets = {
        "Ajuste do modelo à onda de 2019": dict(R0=cfg["beta"] * cfg["infeccioso"],
                                                  N=cfg["N_ef"], E0=cfg["E0"]),
        "Estimativa analítica (Passo 1)": dict(R0=cfg["R0_analitico"],
                                                N=cfg["N_ef"], E0=cfg["E0"]),
        "Personalizado": dict(R0=1.5, N=cfg["N_ef"], E0=cfg["E0"]),
    }
    nome = sb.selectbox("Ponto de partida", list(presets))
    pre = presets[nome]
    k = nome  # troca de preset reinicia os widgets (chaves diferentes)

    R0 = sb.slider("Número básico de reprodução $R_0$", 0.5, 3.0,
                   float(np.clip(pre["R0"], 0.5, 3.0)), 0.01, key=f"R0_{k}")
    latencia = sb.slider("Período de latência (dias)", 1.0, 5.0, float(cfg["latencia"]), 0.5,
                         key=f"lat_{k}")
    infeccioso = sb.slider("Período infeccioso (dias)", 1.0, 7.0, float(cfg["infeccioso"]), 0.5,
                           key=f"inf_{k}")
    sigma, gamma = 1.0 / latencia, 1.0 / infeccioso
    beta = R0 * gamma
    sb.caption(f"σ = {sigma:.3f} dia⁻¹ · γ = {gamma:.3f} dia⁻¹ · β = R₀·γ = {beta:.3f} dia⁻¹")

    N = sb.number_input("População efetiva $N_{ef}$ (em casos notificados)",
                        min_value=100.0, max_value=1e7, value=float(pre["N"]), step=500.0,
                        key=f"N_{k}",
                        help="Não é a população do Brasil: é a população em unidades de casos "
                             "notificados (ρ·N). Ver seção 'Sobre o modelo'.")
    E0 = sb.number_input("Expostos iniciais $E_0$", min_value=0.1, max_value=1000.0,
                         value=float(pre["E0"]), step=1.0, key=f"E0_{k}")
    dias = sb.slider("Duração da simulação (dias)", 60, 365, 189, 1, key=f"dias_{k}")

    sb.header("Cenários")
    imunidade = sb.slider("Imunidade inicial (ex.: vacinação), %", 0, 60, 0, 1,
                          key=f"imu_{k}") / 100
    reducao = sb.slider("Redução de β por intervenção, %", 0, 80, 0, 5, key=f"red_{k}") / 100
    dia_interv = None
    if reducao > 0:
        dia_interv = sb.slider("Dia de início da intervenção", 0, dias - 1,
                               min(40, dias - 1), 1, key=f"di_{k}")

    sb.header("Visualização")
    mostrar_real = sb.checkbox("Sobrepor curva real", value=real_completo is not None,
                               disabled=real_completo is None)
    if real_completo is None:
        sb.caption("Curva real não encontrada em `data/curva_real_h1n1.csv`.")

    # ---------------- Simulação ----------------
    inicio = pd.Timestamp(cfg["inicio"])
    datas = pd.date_range(inicio, periods=dias)
    cen = simular_em_cache(beta, sigma, gamma, N, E0, dias, imunidade, reducao, dia_interv)
    tem_cenario = imunidade > 0 or reducao > 0
    base = simular_em_cache(beta, sigma, gamma, N, E0, dias, 0.0, 0.0, None) if tem_cenario else None

    real = None
    if mostrar_real and real_completo is not None:
        real = real_completo[(real_completo["data"] >= datas[0]) &
                             (real_completo["data"] <= datas[-1])]

    # ---------------- Indicadores ----------------
    i_pico = int(cen["incidencia"].idxmax())
    total = float(cen["incidencia"].sum())
    ataque = 1.0 - cen["S"].iloc[-1] / N
    r_efetivo = R0 * (1 - imunidade) * (1 - reducao)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pico", f"{cen['incidencia'].iloc[i_pico]:.1f} casos/dia")
    c2.metric("Data do pico", datas[i_pico].strftime("%d/%m/%Y") if cen["incidencia"].iloc[i_pico] > 1 else "—")
    c3.metric("Taxa de ataque", f"{100 * ataque:.1f}%")
    c4.metric("Total de casos simulados", f"{total:,.0f}".replace(",", "."))

    if R0 <= 1:
        st.warning("R₀ ≤ 1: o modelo não prevê surto sustentado; a epidemia se extingue.")
    elif r_efetivo <= 1:
        st.info("Com a imunidade e a intervenção escolhidas, o R₀ efetivo é ≤ 1: "
                "o surto não se sustenta.")

    if base is not None:
        evitados = base["incidencia"].sum() - total
        pct = 100 * evitados / base["incidencia"].sum() if base["incidencia"].sum() > 0 else 0
        reducao_pico = 100 * (1 - cen["incidencia"].max() / max(base["incidencia"].max(), 1e-9))
        evitados_txt = f"{evitados:,.0f}".replace(",", ".")
        st.success(f"Impacto do cenário: **{evitados_txt} casos evitados** ({pct:.0f}% do total) "
                   f"e pico {reducao_pico:.0f}% menor, em relação ao cenário base.")

    # ---------------- Abas ----------------
    aba1, aba2, aba3, aba4 = st.tabs(["Simulação", "Compartimentos", "Dados", "Sobre o modelo"])

    with aba1:
        rotulo = "Modelo SEIR (cenário)" if tem_cenario else "Modelo SEIR"
        fig = figura_incidencia(datas, cen, base, real, rotulo, dia_interv)
        st.pyplot(fig)
        plt.close(fig)
        if real is not None:
            sim_dias = cen["incidencia"].to_numpy()[:len(real)]
            obs = real["casos_diarios"].to_numpy()[:len(sim_dias)]
            rmse = float(np.sqrt(np.mean((obs - sim_dias) ** 2)))
            st.caption(f"RMSE entre curva real e modelo no período sobreposto: **{rmse:.2f} casos/dia**.")
        fig = figura_rt(datas, cen)
        st.pyplot(fig)
        plt.close(fig)

    with aba2:
        fig = figura_compartimentos(datas, cen, N)
        st.pyplot(fig)
        plt.close(fig)

    with aba3:
        tabela = cen.round(4)
        tabela.insert(0, "data", datas.strftime("%Y-%m-%d"))
        st.dataframe(tabela, height=360)
        st.download_button("Baixar simulação (CSV)", tabela.to_csv(index=False).encode("utf-8"),
                           file_name="simulacao_seir.csv", mime="text/csv")

    with aba4:
        st.markdown("**Sistema de equações** (com acumulador de incidência $C$):")
        st.latex(r"""
        \frac{dS}{dt}=-\frac{\beta S I}{N},\quad
        \frac{dE}{dt}=\frac{\beta S I}{N}-\sigma E,\quad
        \frac{dI}{dt}=\sigma E-\gamma I,\quad
        \frac{dR}{dt}=\gamma I,\quad
        \frac{dC}{dt}=\sigma E
        """)
        st.markdown(
            "- **β = R₀·γ**, σ = 1/latência, γ = 1/período infeccioso.\n"
            "- A curva do modelo é a **incidência diária** (novos casos/dia, ΔC), comparável aos "
            "casos hospitalizados confirmados do SIVEP-Gripe — e não a prevalência $I(t)$.\n"
            "- **População efetiva $N_{ef}$**: os casos notificados são uma fração desconhecida dos "
            "infectados, e essa fração não é separável do tamanho da população. O modelo usa "
            "$N_{ef}=\\rho N$ (em unidades de casos notificados). A taxa de ataque é a fração de "
            "$N_{ef}$ infectada.\n"
            "- **Intervenção**: multiplica β por $(1-\\text{redução})$ a partir do dia escolhido. "
            "**Imunidade inicial**: move essa fração de S para R em $t=0$.\n"
            "- O $R_t$ mostrado é $R_t=\\dfrac{\\beta(t)}{\\gamma}\\dfrac{S}{N}$."
        )
        st.warning("Ferramenta didática e de apoio à análise de cenários. O modelo assume β constante "
                   "(exceto pela intervenção), população homogênea e não representa previsão oficial.")


if __name__ == "__main__":
    main()
