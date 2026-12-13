# Modelo SEIR para Influenza A (H1N1)pdm09 com dados do SIVEP-Gripe

Projeto da disciplina Elementos de Epidemiologia Computacional (UFRPE).

Calibração e simulação de um modelo compartimental SEIR a partir de microdados
de SRAG do SIVEP-Gripe (OpenDataSUS, 2019), com dashboard interativo.

## Instalação
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Como executar
1. Baixe o INFLUD19 em https://opendatasus.saude.gov.br e coloque em `data/`
   (opcional: `data/curva_real_h1n1.csv` já está no repositório).
2. `python Implantacao.py` — extrai e filtra os casos de H1N1 (OE1).
3. `python calibracao_robusta.py --inicio 2019-04-08` — estima r, R0 e beta (OE3).
4. `python modelo_seir.py` — ajusta o modelo SEIR à curva real (OE2).
5. `streamlit run app.py` — abre o dashboard interativo (OE4).


## Autoria
Lívia Maria Reis Souza da Silva — UFRPE