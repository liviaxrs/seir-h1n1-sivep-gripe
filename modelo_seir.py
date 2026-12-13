"""
Passo 2 - Modelo SEIR: simulação e ajuste à curva real.

Pré-requisito: rodar antes `calibracao_robusta.py` (gera
resultados/parametros_calibrados.json).

Observação conceitual importante
--------------------------------
Os dados do SIVEP-Gripe são NOVOS CASOS HOSPITALIZADOS CONFIRMADOS POR DIA,
e não a prevalência de infecciosos I(t). Por isso o modelo compara os dados
com a INCIDÊNCIA DIÁRIA, obtida de um compartimento acumulador C(t):

    dC/dt = sigma * E        ->    casos_dia(k) = C(k+1) - C(k)

Os casos notificados são uma fração rho da população infectada. Como o
sistema SEIR é homogêneo (se multiplicarmos S, E, I, R e N por rho, a
dinâmica não muda), rho e N não são identificáveis separadamente. Ajustamos
então uma "população efetiva em unidades de casos notificados" (N_ef = rho*N)
com rho = 1. A taxa de ataque (fração de N_ef infectada) continua válida.

Etapa:
  Ajuste de (beta, N_ef, E0) à onda observada (mínimos quadrados em raiz
  quadrada das contagens, que estabiliza a variância de Poisson). Os
  parâmetros ajustados alimentam o dashboard (app.py).

Uso:
    python modelo_seir.py
    python modelo_seir.py --csv data/curva_real_h1n1.csv --show

Dependências: numpy, pandas, scipy, matplotlib.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from calibracao_robusta import CSV_PADRAO, FIG_DIR, SAIDA_DIR, carregar_serie


# ---------------------------------------------------------------------------
# 1. Modelo
# ---------------------------------------------------------------------------
def equacoes_seir(t, y, beta, sigma, gamma, N):
    """EDOs do SEIR com acumulador de incidência C (5º estado)."""
    S, E, I, R, C = y
    infeccao = beta * S * I / N
    return [-infeccao,
            infeccao - sigma * E,
            sigma * E - gamma * I,
            gamma * I,
            sigma * E]


def condicao_inicial(N, E0, sigma, gamma, r):
    """Estado inicial coerente com crescimento exponencial à taxa r.

    No autovetor de crescimento do sistema linearizado, (r + gamma) I = sigma E.
    """
    I0 = sigma * E0 / (gamma + max(r, 0.0))
    return [N - E0 - I0, E0, I0, 0.0, 0.0]


def simular(beta, sigma, gamma, N, E0, dias, r_inicial=0.05) -> pd.DataFrame:
    """Integra o SEIR por `dias` dias e devolve S, E, I, R e a incidência diária."""
    y0 = condicao_inicial(N, E0, sigma, gamma, r_inicial)
    t_eval = np.arange(0, dias + 1)
    sol = solve_ivp(equacoes_seir, (0, dias), y0, t_eval=t_eval,
                    args=(beta, sigma, gamma, N), method="LSODA",
                    rtol=1e-8, atol=1e-8)
    S, E, I, R, C = sol.y
    return pd.DataFrame({
        "t": t_eval[:-1],
        "S": S[:-1], "E": E[:-1], "I": I[:-1], "R": R[:-1],
        "incidencia": np.diff(C),          # casos novos no dia k
    })


def taxa_crescimento_seir(beta, sigma, gamma):
    """Taxa de crescimento exponencial r do SEIR linearizado (raiz positiva de
    (r + sigma)(r + gamma) = beta * sigma)."""
    return 0.5 * (-(sigma + gamma) + np.sqrt((sigma - gamma) ** 2 + 4.0 * beta * sigma))


def simular_cenario(beta, sigma, gamma, N, E0, dias, imunidade=0.0,
                    reducao=0.0, dia_intervencao=None) -> pd.DataFrame:
    """Simula um cenário com imunidade inicial e/ou redução de beta no tempo.

    imunidade       : fração (0-1) da população suscetível já imune em t = 0
                      (ex.: vacinação prévia); é movida de S para R.
    reducao         : fração (0-1) de redução de beta a partir de `dia_intervencao`
                      (ex.: distanciamento, máscaras).
    dia_intervencao : dia (inteiro, contado do início) em que a redução começa.

    Devolve t, S, E, I, R, incidencia e Rt (número de reprodução efetivo).
    """
    r_ini = taxa_crescimento_seir(beta, sigma, gamma)
    S0, E0_, I0, R0_, C0 = condicao_inicial(N, E0, sigma, gamma, r_ini)
    protegidos = imunidade * S0
    y = [S0 - protegidos, E0_, I0, R0_ + protegidos, C0]

    if dia_intervencao is None or reducao <= 0 or dia_intervencao >= dias:
        trechos = [(0, dias, beta)]
    else:
        d = int(max(dia_intervencao, 0))
        trechos = [(0, d, beta), (d, dias, beta * (1.0 - reducao))]

    t_all, est = [], []
    for ini, fim, b in trechos:
        if fim <= ini:
            continue
        sol = solve_ivp(equacoes_seir, (ini, fim), y, t_eval=np.arange(ini, fim + 1),
                        args=(b, sigma, gamma, N), method="LSODA", rtol=1e-8, atol=1e-8)
        t_all.append(sol.t[:-1]); est.append(sol.y[:, :-1])
        y = sol.y[:, -1]
    t = np.concatenate(t_all)
    S, E, I, R, C = np.hstack(est)
    # beta vigente em cada dia
    beta_t = np.where(t >= trechos[-1][0], trechos[-1][2], trechos[0][2])
    incid = np.diff(np.append(C, y[4]))
    return pd.DataFrame({"t": t, "S": S, "E": E, "I": I, "R": R,
                         "incidencia": incid, "Rt": beta_t / gamma * S / N})


# ---------------------------------------------------------------------------
# 2. Ajuste
# ---------------------------------------------------------------------------
def ajustar_modelo(y_obs: np.ndarray, sigma: float, gamma: float,
                   beta0: float, r0_cresc: float, horizonte: int | None = None) -> dict:
    """Ajusta (beta, N_ef, E0) a `y_obs` (casos diários desde t = 0).

    Usa várias condições iniciais de N_ef (múltiplos de início) para evitar
    mínimos locais, e mantém a melhor.
    """
    y_obs = np.asarray(y_obs, dtype=float)
    n = len(y_obs)
    total = y_obs.sum()

    def residuos(theta):
        beta, N, E0 = np.exp(theta)
        try:
            sim = simular(beta, sigma, gamma, N, E0, n, r0_cresc)["incidencia"].to_numpy()
        except Exception:
            return np.full(n, 1e6)
        return np.sqrt(np.clip(sim, 0, None)) - np.sqrt(y_obs)

    lim_inf = np.log([0.05, 1.01 * total, 0.01])
    lim_sup = np.log([5.0, 1e3 * total, 1e4])
    E0_ini = max(1.0, y_obs[:7].mean() / sigma)

    melhor = None
    for fator in (1.5, 3, 10, 50):
        theta0 = np.log([max(beta0, 0.06), fator * total, E0_ini])
        theta0 = np.clip(theta0, lim_inf + 1e-6, lim_sup - 1e-6)
        res = least_squares(residuos, theta0, bounds=(lim_inf, lim_sup),
                            x_scale=1.0, max_nfev=300)
        if melhor is None or res.cost < melhor.cost:
            melhor = res

    beta, N, E0 = np.exp(melhor.x)
    sim = simular(beta, sigma, gamma, N, E0, horizonte or n, r0_cresc)
    S_final = sim["S"].iloc[-1]
    return {
        "beta": beta, "N_ef": N, "E0": E0,
        "R0_modelo": beta / gamma,
        "taxa_ataque": float(1.0 - S_final / N),
        "custo": float(melhor.cost),
        "sim": sim,
    }


# ---------------------------------------------------------------------------
# 3. Métricas
# ---------------------------------------------------------------------------
def metricas(obs: np.ndarray, sim: np.ndarray, obs_suave: np.ndarray) -> dict:
    """Compara observado x simulado (mesmo comprimento)."""
    rmse = float(np.sqrt(np.mean((obs - sim) ** 2)))
    mae = float(np.mean(np.abs(obs - sim)))
    dia_pico_obs = int(np.argmax(obs_suave))
    dia_pico_sim = int(np.argmax(sim))
    return {
        "RMSE": rmse, "MAE": mae,
        "erro_dia_pico": dia_pico_sim - dia_pico_obs,
        "pico_obs_suave": float(obs_suave.max()),
        "pico_sim": float(sim.max()),
        "erro_rel_pico": float((sim.max() - obs_suave.max()) / obs_suave.max()),
    }


# ---------------------------------------------------------------------------
# 4. Figuras
# ---------------------------------------------------------------------------
def figura_ajuste(datas, obs, suave, sim, caminho: Path, titulo: str):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    ax.bar(datas, obs, width=1.0, color="#7ea8f8", alpha=0.6, label="Casos diários (SIVEP-Gripe)")
    ax.plot(datas, suave, color="#d9381e", lw=1.5, label="Média móvel 7 dias")
    ax.plot(datas, sim, color="black", lw=2.5, label="Modelo SEIR (incidência)")
    ax.set_xlabel("Data de início dos sintomas")
    ax.set_ylabel("Casos confirmados por dia")
    ax.set_title(titulo)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, ls="--", alpha=0.4)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Execução
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=CSV_PADRAO)
    ap.add_argument("--params", type=Path, default=SAIDA_DIR / "parametros_calibrados.json")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    SAIDA_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    if not args.params.exists():
        raise SystemExit(f"Arquivo {args.params} não encontrado. "
                         "Rode antes: python calibracao_robusta.py")
    with open(args.params, encoding="utf-8") as f:
        p = json.load(f)

    sigma, gamma = p["sigma"], p["gamma"]
    serie = carregar_serie(args.csv)

    inicio = pd.Timestamp(p["inicio_crescimento"])
    fim = pd.Timestamp(p["fim_onda"])
    pico = pd.Timestamp(p["pico"])
    onda = serie[(serie["data"] >= inicio) & (serie["data"] <= fim)].reset_index(drop=True)
    datas = onda["data"]
    obs = onda["casos_diarios"].to_numpy(dtype=float)
    suave = onda["suave"].to_numpy(dtype=float)
    n = len(onda)

    print("=== Dados da onda ===")
    print(f"{inicio.date()} a {fim.date()} ({n} dias, {int(obs.sum())} casos); "
          f"pico em {pico.date()}.")
    print(f"Parâmetros fixos: sigma = {sigma:.3f}, gamma = {gamma:.3f}; "
          f"beta analítico (Passo 1) = {p['beta']:.4f} (R0 = {p['R0']:.2f})")

    # ---- A. Ajuste na onda inteira ----
    aj = ajustar_modelo(obs, sigma, gamma, p["beta"], p["r"])
    m = metricas(obs, aj["sim"]["incidencia"].to_numpy(), suave)
    print("\n=== A. Ajuste à onda completa ===")
    print(f"beta ajustado = {aj['beta']:.4f} dia^-1  (R0 = beta/gamma = {aj['R0_modelo']:.2f})")
    print(f"N_ef = {aj['N_ef']:.0f} (unidades de casos notificados) | E0 = {aj['E0']:.2f}")
    print(f"Taxa de ataque (fração de N_ef) = {aj['taxa_ataque']:.1%}")
    print(f"RMSE = {m['RMSE']:.2f} casos/dia | MAE = {m['MAE']:.2f} | "
          f"erro no dia do pico = {m['erro_dia_pico']:+d} dias | "
          f"erro no pico = {m['erro_rel_pico']:+.1%}")
    figura_ajuste(datas, obs, suave, aj["sim"]["incidencia"].to_numpy(),
                  FIG_DIR / "seir_ajuste.png",
                  "Modelo SEIR ajustado à onda principal de H1N1pdm09")

    linhas = [{"cenario": "ajuste_completo", **{k: aj[k] for k in
              ("beta", "N_ef", "E0", "R0_modelo", "taxa_ataque")}, **m}]

    pd.DataFrame(linhas).round(4).to_csv(SAIDA_DIR / "ajuste_seir.csv", index=False)
    print(f"\nSalvo em: {SAIDA_DIR}/ajuste_seir.csv e {FIG_DIR}/seir_ajuste.png")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
