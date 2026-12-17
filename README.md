# Previsão de Score de Crédito com Machine Learning

Projeto de estudo em Python que constrói e avalia modelos de classificação para prever o **score de crédito** de clientes de um banco (**Poor**, **Standard** ou **Good**), com foco em **avaliação honesta** do modelo.

> **Sobre os dados:** a base é **fictícia e gerada por IA** (Claude, da Anthropic) por um script deste repositório. A estrutura é inspirada no case do mini curso *Python IA* (Jornada Python, Hashtag Treinamentos, 2024), mas **não contém linhas do material original**.

📓 **Notebook principal:** [`notebooks/analise_score_credito.ipynb`](notebooks/analise_score_credito.ipynb)

## Principais resultados

| Achado | Resultado |
|---|---|
| Estrutura da base | **5.000 clientes × 8 meses** (40.000 linhas), não 40.000 clientes |
| Baseline (chutar sempre "Standard") | **53,0%** de acurácia |
| Melhores modelos (validação cruzada agrupada por cliente) | **≈ 73%** de acurácia, **F1 macro ≈ 0,71** (regressão logística, Random Forest e Gradient Boosting empatam) |
| Efeito de dividir treino/teste por linha em vez de por cliente | Random Forest: 78,6% → **72,6%**; KNN escalado: 77,6% → **63,4%**; KNN sem escala: 68,3% → **45,4%** (abaixo do baseline) |
| Variáveis mais importantes (permutação) | `mix_credito`, `juros_emprestimo`, `dias_atraso` |
| Onde o modelo erra | quase só entre classes vizinhas; **Good** é a mais difícil (revocação de 62%) |

![A armadilha do split](images/comparacao_split.png)
![Importância por permutação](images/importancia_permutacao.png)

## O que há além do case do curso

- **Estrutura cliente × mês:** o notebook identifica que cada cliente tem vários registros e que a maioria das colunas não muda entre os meses.
- **Vazamento de dados:** divisão treino/teste **por cliente** (`GroupShuffleSplit`) e validação cruzada agrupada (`GroupKFold`), com a medição de quanto o split por linha infla a acurácia.
- **Pré-processamento correto com pipelines:** `OrdinalEncoder` com ordem explícita para `mix_credito`, `OneHotEncoder` para variáveis nominais e `StandardScaler` onde importa (KNN, regressão logística), em vez de `LabelEncoder` em tudo.
- **Avaliação completa:** baseline, F1 macro, relatório por classe e matriz de confusão, além da acurácia.
- **Cinco modelos comparados:** baseline, KNN, regressão logística, Random Forest e Gradient Boosting.
- **Importância por permutação** no conjunto de teste, no lugar da importância interna da floresta.
- **Previsão de novos clientes com probabilidades**, e uma demonstração do erro clássico de refazer o codificador com os dados novos.

## Estrutura

```
├── data/
│   ├── clientes_sintetico.csv          # 5.000 clientes x 8 meses
│   └── novos_clientes_sintetico.csv    # 5 clientes de exemplo, sem score
├── images/                             # gráficos gerados pelo notebook
├── notebooks/
│   └── analise_score_credito.ipynb
├── src/
│   └── gerar_base_sintetica.py         # gera as bases (semente fixa, reproduzível)
├── requirements.txt
└── README.md
```

## Como rodar

```bash
git clone https://github.com/brutoledo05/NOME-DO-REPOSITORIO.git
cd NOME-DO-REPOSITORIO
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/analise_score_credito.ipynb
```

O notebook leva cerca de 1 minuto para rodar. Para regenerar as bases: `python src/gerar_base_sintetica.py`.

## Sobre a base sintética

- Cada cliente recebe uma "qualidade de crédito" latente. As variáveis financeiras são geradas a partir dela **com bastante ruído**, e o score de cada mês depende dela mais um choque mensal (por isso o score de um cliente pode mudar de um mês para outro).
- Algumas variáveis **não têm efeito de propósito** (profissão, taxa de uso do crédito, comportamento de pagamento), para o notebook mostrar que o modelo as ignora.
- Como as relações foram embutidas pelo gerador, a análise mostra que o **método as recupera**, não que existam em clientes reais.

## Tecnologias

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

## Limitações

- Base sintética: relações mais limpas e quase lineares do que em dados reais. O empate entre modelo simples e sofisticados **não** deve ser generalizado.
- Sem ajuste de hiperparâmetros e sem calibração de probabilidades.
- Cada linha é tratada isoladamente; a série temporal de cada cliente não é aproveitada.
- Usar idade e profissão em decisões de crédito exige cuidado ético e legal.

## Créditos

Dados sintéticos gerados por IA (Claude, Anthropic), com estrutura inspirada no case do mini curso *Python IA* (Jornada Python, Hashtag Treinamentos, 2024). Análise, extensões e textos: Bruno Toledo Bispo.
