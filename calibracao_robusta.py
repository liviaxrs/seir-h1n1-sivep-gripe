"""
Passo 1 - Calibração robusta de r, R0 e beta para Influenza A (H1N1)pdm09.

Melhorias em relação ao calibracao.py original:
  1. Completa o calendário com zeros (dias sem casos).
  2. Escolhe a onda epidêmica de forma explícita (início detectado pela média
     móvel de 7 dias, ou informado manualmente com --inicio).
  3. Estima r pela incidência DIÁRIA com regressão de Poisson (link log) com
     correção de superdispersão (quase-Poisson), e não pelos casos acumulados.
     Isso fornece intervalo de confiança para r.
  4. Análise de sensibilidade: varia a janela de ajuste, o período de latência
     e o período infeccioso, e reporta a faixa de R0.

Uso:
    python calibracao_robusta.py
    python calibracao_robusta.py --csv data/curva_real_h1n1.csv --inicio 2019-04-01

Dependências: numpy, pandas, scipy, matplotlib.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
CSV_PADRAO = BASE_DIR / "Data" / "curva_real_h1n1.csv"
SAIDA_DIR = BASE_DIR / "resultados"
FIG_DIR = BASE_DIR / "figuras"

# Valores centrais (literatura) usados na estimativa principal
LATENCIA_CENTRAL = 2.0      # dias
INFECCIOSO_CENTRAL = 3.0    # dias
DURACAO_CENTRAL = 21        # dias de janela de ajuste

# Faixas da análise de sensibilidade
DURACOES = (14, 21, 28, 35)
LATENCIAS = (1.0, 2.0, 3.0)
INFECCIOSOS = (2.0, 3.0, 4.0)


# ---------------------------------------------------------------------------
# 1. Dados
# ---------------------------------------------------------------------------
def carregar_serie(caminho: Path) -> pd.DataFrame:
    """Lê o CSV gerado por Implantacao.py e devolve calendário completo.

    Retorna DataFrame com colunas: data, casos_diarios, suave (média móvel 7d).
    """
    df = pd.read_csv(caminho)
    # utc=True aceita datas com ou sem fuso (ex.: "+00:00"); depois removemos o fuso
    df["data"] = pd.to_datetime(df["DT_SIN_PRI"], utc=True).dt.tz_localize(None).dt.normalize()
    serie = df.groupby("data")["casos_diarios"].sum()

    calendario = pd.date_range(serie.index.min(), serie.index.max(), freq="D")
    serie = serie.reindex(calendario, fill_value=0).rename_axis("data").reset_index()
    serie["suave"] = serie["casos_diarios"].rolling(7, center=True, min_periods=1).mean()
    return serie


def detectar_onda(serie: pd.DataFrame, limiar_inicio: float = 0.10,
                  limiar_fim: float = 0.10) -> dict:
    """Detecta a onda principal pela média móvel de 7 dias.

    - pico: máximo da série suavizada;
    - inicio: último dia ANTES do pico em que a série suavizada ficou
      abaixo de `limiar_inicio` * pico (início da subida sustentada);
    - fim: primeiro dia DEPOIS do pico em que a série fica abaixo de
      `limiar_fim` * pico.
    """
    suave = serie["suave"].to_numpy()
    i_pico = int(np.argmax(suave))
    valor_pico = suave[i_pico]

    antes = np.where(suave[:i_pico] <= limiar_inicio * valor_pico)[0]
    i_inicio = int(antes[-1]) if len(antes) else 0

    depois = np.where(suave[i_pico:] <= limiar_fim * valor_pico)[0]
    i_fim = i_pico + int(depois[0]) if len(depois) else len(suave) - 1

    return {
        "inicio": serie["data"].iloc[i_inicio],
        "pico": serie["data"].iloc[i_pico],
        "fim": serie["data"].iloc[i_fim],
        "valor_pico_suave": float(valor_pico),
    }


# ---------------------------------------------------------------------------
# 2. Regressão de Poisson (IRLS) com correção de superdispersão
# ---------------------------------------------------------------------------
def regressao_poisson(y: np.ndarray, t: np.ndarray, max_iter: int = 100,
                      tol: float = 1e-10) -> dict:
    """Ajusta log E[y] = a + r*t por IRLS e devolve r com IC de 95%.

    O erro-padrão é multiplicado pela raiz do parâmetro de dispersão
    (estatística qui-quadrado de Pearson / graus de liberdade), o que
    equivale a um modelo quase-Poisson e evita IC estreito demais quando
    a contagem é superdispersa (como em dados de notificação).
    """
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(t, dtype=float), t.astype(float)])

    # chute inicial: regressão linear de log(y+0.5)
    beta = np.linalg.lstsq(X, np.log(y + 0.5), rcond=None)[0]
    for _ in range(max_iter):
        eta = X @ beta
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        W = mu
        XtW = X.T * W
        beta_novo = np.linalg.solve(XtW @ X, XtW @ z)
        if np.max(np.abs(beta_novo - beta)) < tol:
            beta = beta_novo
            break
        beta = beta_novo

    mu = np.exp(X @ beta)
    gl = len(y) - X.shape[1]
    dispersao = max(float(np.sum((y - mu) ** 2 / mu) / gl), 1.0) if gl > 0 else 1.0
    cov = dispersao * np.linalg.inv((X.T * mu) @ X)
    ep_r = float(np.sqrt(cov[1, 1]))
    r = float(beta[1])
    z975 = stats.norm.ppf(0.975)
    return {
        "r": r, "r_inf": r - z975 * ep_r, "r_sup": r + z975 * ep_r,
        "ep_r": ep_r, "intercepto": float(beta[0]), "dispersao": dispersao,
        "n": len(y),
    }


# ---------------------------------------------------------------------------
# 3. Relação r -> R0 (SEIR com períodos exponencialmente distribuídos)
# ---------------------------------------------------------------------------
def r0_seir(r: float, latencia: float, infeccioso: float) -> float:
    sigma, gamma = 1.0 / latencia, 1.0 / infeccioso
    return (1.0 + r / sigma) * (1.0 + r / gamma)


def estimar_janela(serie: pd.DataFrame, inicio: pd.Timestamp, duracao: int) -> dict:
    fim = inicio + pd.Timedelta(days=duracao - 1)
    s = serie[(serie["data"] >= inicio) & (serie["data"] <= fim)]
    t = np.arange(len(s))
    res = regressao_poisson(s["casos_diarios"].to_numpy(), t)
    res.update({"inicio": inicio, "fim": fim, "duracao": duracao})
    return res


# ---------------------------------------------------------------------------
# 4. Análise de sensibilidade
# ---------------------------------------------------------------------------
def analise_sensibilidade(serie: pd.DataFrame, inicio: pd.Timestamp,
                          pico: pd.Timestamp) -> pd.DataFrame:
    linhas = []
    for dur in DURACOES:
        # a janela deve terminar antes do pico, senão não é fase de crescimento
        if inicio + pd.Timedelta(days=dur - 1) > pico:
            print(f"  [aviso] janela de {dur} dias ultrapassa o pico e foi ignorada.")
            continue
        ajuste = estimar_janela(serie, inicio, dur)
        for lat in LATENCIAS:
            for inf in INFECCIOSOS:
                r0 = r0_seir(ajuste["r"], lat, inf)
                linhas.append({
                    "duracao": dur, "latencia": lat, "infeccioso": inf,
                    "r": ajuste["r"], "r_inf": ajuste["r_inf"], "r_sup": ajuste["r_sup"],
                    "R0": r0,
                    "R0_inf": r0_seir(ajuste["r_inf"], lat, inf),
                    "R0_sup": r0_seir(ajuste["r_sup"], lat, inf),
                    "beta": r0 / inf,
                })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# 5. Figuras
# ---------------------------------------------------------------------------
def figura_ajuste(serie, onda, ajuste, caminho: Path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    ax.bar(serie["data"], serie["casos_diarios"], width=1.0, color="#7ea8f8",
           alpha=0.6, label="Casos diários")
    ax.plot(serie["data"], serie["suave"], color="#d9381e", lw=2,
            label="Média móvel 7 dias")
    ax.axvspan(ajuste["inicio"], ajuste["fim"], color="gold", alpha=0.3,
               label=f"Janela de ajuste ({ajuste['duracao']} dias)")
    t = np.arange(ajuste["duracao"])
    datas = pd.date_range(ajuste["inicio"], periods=ajuste["duracao"])
    ax.plot(datas, np.exp(ajuste["intercepto"] + ajuste["r"] * t), color="black",
            lw=2.5, label=f"Ajuste exp. (r = {ajuste['r']:.3f} dia$^{{-1}}$)")
    ax.axvline(onda["pico"], color="gray", ls=":", label="Pico (média móvel)")
    ax.set_xlabel("Data de início dos sintomas")
    ax.set_ylabel("Casos confirmados por dia")
    ax.set_title("Ajuste exponencial (Poisson) na fase inicial da onda principal")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, ls="--", alpha=0.4)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def figura_sensibilidade(tab: pd.DataFrame, caminho: Path):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)

    # (a) R0 x duração da janela (parâmetros biológicos centrais)
    c = tab[(tab["latencia"] == LATENCIA_CENTRAL) & (tab["infeccioso"] == INFECCIOSO_CENTRAL)]
    axs[0].errorbar(c["duracao"], c["R0"],
                    yerr=[c["R0"] - c["R0_inf"], c["R0_sup"] - c["R0"]],
                    fmt="o-", capsize=4, color="#1f4e9c")
    axs[0].axhline(1, color="gray", ls=":")
    axs[0].set_xlabel("Duração da janela de ajuste (dias)")
    axs[0].set_ylabel("$R_0$ (IC 95%)")
    axs[0].set_title("(a) Sensibilidade à janela")
    axs[0].grid(True, ls="--", alpha=0.4)

    # (b) mapa de calor latência x período infeccioso na janela central
    dur = DURACAO_CENTRAL if DURACAO_CENTRAL in tab["duracao"].values else tab["duracao"].iloc[0]
    m = tab[tab["duracao"] == dur].pivot(index="latencia", columns="infeccioso", values="R0")
    im = axs[1].imshow(m.values, origin="lower", cmap="viridis", aspect="auto")
    axs[1].set_xticks(range(len(m.columns)), [f"{x:g}" for x in m.columns])
    axs[1].set_yticks(range(len(m.index)), [f"{x:g}" for x in m.index])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            axs[1].text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center",
                        color="white", fontsize=10)
    axs[1].set_xlabel("Período infeccioso (dias)")
    axs[1].set_ylabel("Período de latência (dias)")
    axs[1].set_title(f"(b) $R_0$ x parâmetros biológicos (janela de {dur} dias)")
    fig.colorbar(im, ax=axs[1])
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Execução
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=CSV_PADRAO, help="CSV da curva real")
    ap.add_argument("--inicio", type=str, default=None,
                    help="Início manual da fase de crescimento (AAAA-MM-DD)")
    ap.add_argument("--duracao", type=int, default=DURACAO_CENTRAL,
                    help="Janela de ajuste da estimativa central (dias)")
    ap.add_argument("--show", action="store_true", help="Mostrar figuras na tela")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    SAIDA_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    serie = carregar_serie(args.csv)
    onda = detectar_onda(serie)
    inicio = pd.Timestamp(args.inicio) if args.inicio else onda["inicio"]

    print("=== Série e onda ===")
    print(f"Período: {serie['data'].min().date()} a {serie['data'].max().date()} "
          f"({len(serie)} dias, {int(serie['casos_diarios'].sum())} casos)")
    print(f"Onda principal: início {onda['inicio'].date()} | pico {onda['pico'].date()} "
          f"({onda['valor_pico_suave']:.1f} casos/dia) | fim {onda['fim'].date()}")
    print(f"Início da fase de crescimento usado: {inicio.date()}"
          f"{' (manual)' if args.inicio else ' (automático)'}")

    # estimativa central
    ajuste = estimar_janela(serie, inicio, args.duracao)
    r0 = r0_seir(ajuste["r"], LATENCIA_CENTRAL, INFECCIOSO_CENTRAL)
    r0_inf = r0_seir(ajuste["r_inf"], LATENCIA_CENTRAL, INFECCIOSO_CENTRAL)
    r0_sup = r0_seir(ajuste["r_sup"], LATENCIA_CENTRAL, INFECCIOSO_CENTRAL)
    sigma, gamma = 1 / LATENCIA_CENTRAL, 1 / INFECCIOSO_CENTRAL
    beta = r0 * gamma
    dobra = np.log(2) / ajuste["r"] if ajuste["r"] > 0 else float("inf")

    print("\n=== Estimativa central (Poisson, incidência diária) ===")
    print(f"Janela: {ajuste['inicio'].date()} a {ajuste['fim'].date()} ({ajuste['duracao']} dias)")
    print(f"r  = {ajuste['r']:.4f} dia^-1  (IC95%: {ajuste['r_inf']:.4f} a {ajuste['r_sup']:.4f})")
    print(f"Tempo de duplicação = {dobra:.1f} dias | dispersão = {ajuste['dispersao']:.2f}")
    print(f"R0 = {r0:.2f}  (IC95%: {r0_inf:.2f} a {r0_sup:.2f})")
    print(f"beta = {beta:.4f} dia^-1 | sigma = {sigma:.3f} | gamma = {gamma:.3f}")

    # sensibilidade
    print("\n=== Análise de sensibilidade ===")
    tab = analise_sensibilidade(serie, inicio, onda["pico"])
    if tab.empty:
        raise SystemExit("Nenhuma janela válida: ajuste --inicio ou DURACOES.")
    print(f"R0 variou de {tab['R0'].min():.2f} a {tab['R0'].max():.2f} "
          f"({len(tab)} combinações).")
    resumo = tab.groupby("duracao")["R0"].agg(["min", "median", "max"]).round(2)
    print(resumo.to_string())

    tab.round(4).to_csv(SAIDA_DIR / "sensibilidade_R0.csv", index=False)
    figura_ajuste(serie, onda, ajuste, FIG_DIR / "calibracao_ajuste.png")
    figura_sensibilidade(tab, FIG_DIR / "calibracao_sensibilidade.png")

    # parâmetros para o Passo 2
    params = {
        "inicio_onda": str(onda["inicio"].date()),
        "pico": str(onda["pico"].date()),
        "fim_onda": str(onda["fim"].date()),
        "inicio_crescimento": str(inicio.date()),
        "duracao_janela": ajuste["duracao"],
        "r": ajuste["r"], "r_inf": ajuste["r_inf"], "r_sup": ajuste["r_sup"],
        "latencia": LATENCIA_CENTRAL, "infeccioso": INFECCIOSO_CENTRAL,
        "sigma": sigma, "gamma": gamma,
        "R0": r0, "R0_inf": r0_inf, "R0_sup": r0_sup, "beta": beta,
    }
    with open(SAIDA_DIR / "parametros_calibrados.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    print(f"\nSalvo em: {SAIDA_DIR}/ (CSV, JSON) e {FIG_DIR}/ (PNG).")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()