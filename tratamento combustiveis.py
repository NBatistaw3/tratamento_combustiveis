# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 16:24:53 2026

@author: nathi
"""

# Análise de Consumo de Combustíveis - base anonimizada

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import locale


#%% Eficiência e Desempenho base 2024 e 2025


fuel_familia = pd.read_excel(r'seu_arquivo')

base_24_25 = fuel_familia[fuel_familia['data_convert'].dt.year.between(2024, 2025)].copy()
base_24_25['data_convert'].min()
base_24_25['data_convert'].max()

base_24_25['Litros'].describe()
base_24_25['Preço Unitário'].describe()
acima_10_unit = base_24_25[base_24_25['Preço Unitário'] > 10]
acima_10_unit.describe()

acima_10_unit['Combustível'].value_counts()

'''Preço unitário incompatível com a relação R$/L. 
Os veículos com mais erros de preenchimento abastecem 
com ARLA 32. Problema na coleta de dados. Confirmado na linha 30, onde o preço df indica todos os
combustíveis que estão acima de um limite arbitrário (definido por mim) de R$ 10,00 por unidade de medida.'''

base_24_25['Fabricaçao'] = base_24_25['Ano Veículo'].astype(str).str.extract(r'^(\d{4})').astype(float)

fabricação = base_24_25[base_24_25['Fabricaçao'] > 2025].sort_values(by='Fabricaçao', ascending=False)


display(fabricação['Fabricaçao'])

base_24_25.info()
base_24_25['Tipo Veículo'].nunique()

gas_fabric = pd.crosstab(
    base_24_25['Combustível'], 
    base_24_25['Tipo Veículo'],
    normalize=True,
    margins=True, 
    margins_name='Total')
gas_fabric = gas_fabric.map(lambda x: f"{x:.1%}".replace('.', ','))
'''v. leves são responsáveis por 70% dos abastecimentos no período'''

info_tipo = base_24_25.groupby('Tipo Veículo')
info_tipo.describe().T
info_tipo.size()

# veículos leves:

dados_vleves = base_24_25[base_24_25['Tipo Veículo'] == 'V.LEVE'].copy()

horario = pd.to_datetime(dados_vleves['Horário'], errors='coerce')
dados_vleves['datetime'] = (
    dados_vleves['data_convert'].dt.normalize()
    + (horario - horario.dt.normalize())
)


dados_vleves_under80 = dados_vleves[dados_vleves['Litros'].between(1, 80)].copy() #capacidade adequada para o perfil LEVE
dados_vleves_under80 = dados_vleves_under80[dados_vleves_under80['R$ abastecido'].between(3, 640)].copy() #valor de tanque cheio
dados_vleves_under80 = dados_vleves_under80.sort_values(['Placa', 'datetime', 'KM/Horímetro'])
dados_vleves_under80.describe(percentiles=np.arange(0.1, 1.0, 0.1))

placas_excluir = ['ROC-1001', 'UAB4H32', 'MTT-1935', 'QRB-3438', 'RQR6G56']
dados_filtrados = dados_vleves_under80[~dados_vleves_under80['Placa'].isin(placas_excluir)]

# identificar horarios de maior abastecimento
hora = pd.to_datetime(dados_filtrados['Horário'].astype(str)).dt.hour

condicoes = [
    (hora >= 0) & (hora < 6),
    (hora >= 6) & (hora < 9),
    (hora >= 9) & (hora < 12),
    (hora >= 12) & (hora <= 15),
    (hora >= 15) & (hora <= 18),
    (hora >= 18) & (hora <= 21),
    (hora >= 21) & (hora <= 23)
]

faixas = ['00:00 e 5:59', '6:00 e 8:59', '9:00 e 11:59', '12:00 e 14:59', '15:00 e 17:59','18:00 e 20:59', '21:00 e 23:59']

dados_filtrados['faixa_horaria'] = np.select(condicoes, faixas, default='Não informado')
dados_filtrados['faixa_horaria'].value_counts(normalize=True) * 100


''' variação no uso de combustível verificado a partir do comportamento/opção devido a problemas no sistema de coleta
que não contabiliza de acordo com a unidade de medida adequada o ARLA 32 e o GNV. Outro motivo, é a diferença intrínseca 
que cada tipo de combustível causa no desempenho do veículo, demandando mais ou menos litragem e enviesando o resultado.'''

variacao_combustivel = pd.crosstab(
    dados_vleves['data_convert'].dt.to_period('Q'), 
    dados_vleves['Combustível'],
    normalize='index',
) * 100
ax = variacao_combustivel.plot(marker='o', figsize=(12, 6))

for linha in ax.lines:
    for x, y in zip(linha.get_xdata(), linha.get_ydata()):
        ax.annotate(
            f'{y:.1f}%',
            xy=(x, y),
            xytext=(0, 8),
            textcoords='offset points',
            ha='center',
            fontsize=8
        )
        
ax.set_ylim(0, 112)
ax.margins(x=0.08)

plt.title('Combustível por Trimestre', fontsize=13, pad=15)

plt.ylabel('Percentual (%)')
plt.xlabel('Trimestre')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
#%%

#%% agrupando por placa para contabilizar o km rodado 'final - inicial'
km_placa_ok = dados_filtrados.groupby('Placa').agg(
    primeiro_abast=('datetime', 'first'),
    ultimo_abast=('datetime', 'last'),
    km_inicial=('KM/Horímetro', 'first'),
    km_final=('KM/Horímetro', 'last'),
    n_abast=('KM/Horímetro', 'size'),
    fabricaçao=('Fabricaçao', 'first'),
    litros_total=('Litros', 'sum'),
    valor_total=('R$ abastecido', 'sum'),
    responsavel=('Responsável', 'first'),
)
km_placa_ok['km_rodado'] = km_placa_ok['km_final'] - km_placa_ok['km_inicial']
km_placa_ok['KM/Litro'] = km_placa_ok['km_rodado'] / km_placa_ok['litros_total']
km_placa_ok['R$/KM'] = km_placa_ok['valor_total'] / km_placa_ok['km_rodado']


cond_ok = km_placa_ok['km_rodado'].between(11, 400000)
km_placa_ok = km_placa_ok[cond_ok].copy()
km_placa_out = km_placa_ok[~cond_ok].copy()



km_placa_ok['idade_veic'] = 2025 - km_placa_ok['fabricaçao']

pearson_km_idade  = km_placa_ok[['KM/Litro', 'idade_veic']].corr(method='pearson')
display(pearson_km_idade)

from scipy.stats import pearsonr

df_limpo = km_placa_ok[['n_abast', 'idade_veic']].dropna()
corr, p_valor = pearsonr(df_limpo['n_abast'], df_limpo['idade_veic'])

print(f"Correlação (r): {corr:.4f}")
print(f"P-valor: {p_valor:.6f}")

#%% medidas de posição e dispersão

# KM/L por placa
km_placa_ok[['KM/Litro', 'valor_total', 'R$/KM', 'idade_veic']].describe()
km_placa_ok['KM/Litro'].mean()

# R$/KM

km_placa_ok['R$/KM'].mean()

# Responsável/KM/R$

agrupar_resp = km_placa_ok.groupby('responsavel').agg(
    real_km=('R$/KM', 'mean'),
    km_medio=('km_rodado', 'mean')
)

correlacaop = agrupar_resp[['real_km', 'km_medio']].corr()
agrupar_resp.describe()


#%% Alerta de Fraudes
# cruzar capacidade do tanque com a quantidade abastecida

dados_vleves['acima80'] = np.where(dados_vleves['Litros']<=70, 'Dentro do limite da categoria',
                          np.where((dados_vleves['Litros']>70) & (dados_vleves['Litros']<=80), 'ATENÇÃO',
                          np.where(dados_vleves['Litros']>80, 'ALERTA! Muito acima do limite',
                                   'outros')))

dados_vleves.drop(columns=['Unnamed: 0'], inplace=True)

alerta_inconsistência = dados_vleves[dados_vleves['acima80'] != 'Dentro do limite da categoria'].copy()
alerta_inconsistencia = alerta_inconsistência

cross_alerta = pd.crosstab(
    alerta_inconsistencia['Responsável'],
    alerta_inconsistência['acima80'],
)

cores = ['#8D6E63', '#B71C1C']
ax = cross_alerta.plot(kind="bar", color=cores, figsize=(8, 5))
ax.set_title("Inconsistências por Responsável")
ax.set_xlabel("Motorista responsável")
ax.set_ylabel("Abastecimentos acima do limite")
ax.legend(title="Alerta")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


alerta_posto = pd.crosstab(
    alerta_inconsistencia['Posto'],
    alerta_inconsistencia['acima80'],
    
)


cross_resp_posto = pd.crosstab(
    alerta_inconsistencia['Responsável'],
    alerta_inconsistencia['Posto'],
)

mylena = alerta_inconsistencia[alerta_inconsistencia['Responsável'] == 'MYLENA']

cross_mylena = pd.crosstab(
    mylena['Placa'],
    mylena['acima80'],
    margins=True,
    margins_name='Total'
)

print(cross_mylena)

mylena_max_alerta_placa = mylena[mylena['acima80'] == 'ALERTA! Muito acima do limite']
cross_mylena_placa = pd.crosstab(
    mylena_max_alerta_placa['Posto'],
    mylena_max_alerta_placa['Placa'],
    margins=True,
    margins_name='Total'
)


#%% emissão de CO2



