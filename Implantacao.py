import pandas as pd

def preparar_dados_sivep(caminho_arquivo: str) -> pd.DataFrame:
    # 1. Definir as colunas alvo baseadas no dicionário de dados atualizado
    colunas_necessarias = [
        'DT_SIN_PRI',  # Data de início dos sintomas
        'POS_PCRFLU',  # Resultado do RT-PCR para Influenza
        'TP_FLU_PCR',  # Qual Influenza (A ou B)
        'PCR_FLUASU'   # Qual subtipo (H1N1, H3N2, etc.)
    ]
    
    print("Carregando arquivo CSV (isso pode demorar dependendo do tamanho)...")
    # Os arquivos do SIVEP-Gripe geralmente usam ponto e vírgula e codificação ISO
    df = pd.read_csv(
        caminho_arquivo, 
        sep=';', 
        encoding='ISO-8859-1', 
        usecols=colunas_necessarias,
        low_memory=False
    )
    
    print(f"Total de registros originais: {len(df)}")

    # 2. Aplicar a filtragem estrita para Influenza A (H1N1)
    # POS_PCRFLU == 1 (Positivo para Influenza)
    # TP_FLU_PCR == 1 (Influenza A)
    # PCR_FLUASU == 1 (Influenza A(H1N1)pdm09)
    filtro_h1n1 = (
        (df['POS_PCRFLU'] == 1.0) & 
        (df['TP_FLU_PCR'] == 1.0) & 
        (df['PCR_FLUASU'] == 1.0)
    )
    df_filtrado = df.loc[filtro_h1n1].copy()
    
    print(f"Casos confirmados de H1N1 encontrados: {len(df_filtrado)}")

    # 3. Tratamento temporal
    
    # dayfirst=True ajuda se a data estiver no formato brasileiro DD-MM-AAAA
    df_filtrado['DT_SIN_PRI'] = pd.to_datetime(
        df_filtrado['DT_SIN_PRI'], 
        errors='coerce',
        dayfirst=True
    )
    
    # Remover casos onde a data dos sintomas está ausente ou inválida
    df_filtrado = df_filtrado.dropna(subset=['DT_SIN_PRI'])

    # 4. Agrupamento para gerar a série temporal
    # Contar quantos casos ocorreram em cada dia
    serie_temporal = df_filtrado.groupby('DT_SIN_PRI').size().reset_index(name='casos_diarios')
    
    # Ordenar cronologicamente
    serie_temporal = serie_temporal.sort_values('DT_SIN_PRI').reset_index(drop=True)
    
    return serie_temporal


if __name__ == "__main__":
    from pathlib import Path
    BASE = Path(__file__).resolve().parent
    caminho_csv = BASE / "data" / "INFLUD19-23-03-2026.csv"   # baixar do OpenDataSUS
    curva_real = preparar_dados_sivep(str(caminho_csv))
    curva_real.to_csv(BASE / "data" / "curva_real_h1n1.csv", index=False)