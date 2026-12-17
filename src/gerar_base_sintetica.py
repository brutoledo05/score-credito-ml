"""
Gera uma base FICTÍCIA de score de crédito, criada do zero.

- Nenhuma linha vem da base do curso: todos os valores são sorteados por este script
  (semente fixa => resultado reproduzível).
- A estrutura (colunas, formato "cliente x mês" e tipos de relação com o score)
  foi inspirada no case "Score de Crédito" do mini curso Python Insights/Jornada Python
  (Hashtag Treinamentos, 2024).
- Cada cliente tem uma "qualidade de crédito" latente (z). As variáveis financeiras são
  geradas a partir de z com bastante ruído, e o score de cada mês depende de z mais um
  choque mensal. Por isso o score de um mesmo cliente pode mudar de mês para mês.
- Algumas variáveis não têm nenhum efeito de propósito (ex.: profissão, taxa de uso do
  crédito, comportamento de pagamento), para o notebook mostrar que o modelo as ignora.

Uso:  python src/gerar_base_sintetica.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2024
N_CLIENTES = 5_000
N_MESES = 8
N_NOVOS = 5
PASTA = Path(__file__).resolve().parent.parent / "data"

PROFISSOES = ["advogado", "arquiteto", "cientista", "contador", "desenvolvedor", "empresario",
              "engenheiro", "escritor", "gerente", "gerente_midia", "jornalista", "mecanico",
              "medico", "musico", "professor"]
COMPORTAMENTOS = ["baixo_gasto_pagamento_baixo", "baixo_gasto_pagamento_medio", "baixo_gasto_pagamento_alto",
                  "alto_gasto_pagamento_baixos", "alto_gasto_pagamento_medio", "alto_gasto_pagamento_alto"]


def _clip_int(x, lo, hi):
    return np.clip(np.round(x), lo, hi).astype(int)


def gerar_clientes(n, seed, z=None):
    """Atributos que (quase) não mudam ao longo dos meses.

    z (opcional): qualidade de crédito latente fixada, usada para criar clientes de exemplo
    com perfis variados. Se None, é sorteada.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, n) if z is None else np.asarray(z, dtype=float)  # qualidade de crédito latente
    idade = _clip_int(rng.normal(33, 10.5, n), 18, 56)
    salario = np.clip(np.exp(rng.normal(10.5, 0.75, n) + 0.12 * z), 7_000, 180_000).round(2)
    u = z + rng.normal(0, 0.9, n)                             # mix de crédito: sinal de z com ruído
    # cortes fixos (~30% Bom, ~24% Ruim); u tem desvio-padrão teórico de ≈ 1,345
    mix = np.where(u > 0.705, "Bom", np.where(u < -0.950, "Ruim", "Normal"))
    return pd.DataFrame({
        "z": z,
        "idade_base": idade,
        "profissao": rng.choice(PROFISSOES, n),
        "salario_anual": salario,
        "num_contas": _clip_int(5.4 - 1.5 * z + rng.normal(0, 2.4, n), 0, 11),
        "num_cartoes": _clip_int(5.5 - 1.4 * z + rng.normal(0, 2.2, n), 0, 11),
        "juros_emprestimo": _clip_int(14.5 - 5.0 * z + rng.normal(0, 5.5, n), 1, 34),
        "num_emprestimos": _clip_int(3.5 - 1.1 * z + rng.normal(0, 2.3, n), 0, 9),
        "num_verificacoes_credito": _clip_int(5.8 - 1.8 * z + rng.normal(0, 3.4, n), 0, 17),
        "mix_credito": mix,
        "divida_total": np.clip(np.exp(7.0 - 0.45 * z + rng.normal(0, 0.8, n)), 1, 5_000).round(2),
        "historico_base": _clip_int(221 + 40 * z + rng.normal(0, 90, n), 1, 395),
        "investimento_mensal": np.maximum(0, 55 + 10 * z + rng.gamma(2.0, 17, n) - 34).round(2),
        "dias_atraso_base": 21 - 7.0 * z + rng.normal(0, 10, n),
        "pagtos_atrasados_base": 13.3 - 3.0 * z + rng.normal(0, 5.2, n),
        "emprestimo_carro": rng.binomial(1, 0.31, n),
        "emprestimo_casa": rng.binomial(1, 0.51, n),
        "emprestimo_pessoal": rng.binomial(1, 0.31, n),
        "emprestimo_credito": rng.binomial(1, 0.32, n),
        "emprestimo_estudantil": rng.binomial(1, 0.31, n),
    })


def expandir_meses(clientes, n_meses, seed, ids):
    """Cria uma linha por cliente e por mês, com variação mensal e o score."""
    rng = np.random.default_rng(seed + 1)
    n = len(clientes)
    linhas = []
    for mes in range(1, n_meses + 1):
        d = clientes.copy()
        d.insert(0, "id_cliente", ids)
        d.insert(1, "mes", mes)
        d["idade"] = d["idade_base"] + (mes > 6) * rng.binomial(1, 0.3, n)   # alguns fazem aniversário
        d["dias_atraso"] = _clip_int(d["dias_atraso_base"] + rng.normal(0, 3, n), 0, 62)
        d["num_pagamentos_atrasados"] = _clip_int(d["pagtos_atrasados_base"] + rng.normal(0, 2, n), 0, 25)
        d["taxa_uso_credito"] = np.clip(rng.normal(32, 5, n), 20, 50)          # sem efeito (de propósito)
        d["idade_historico_credito"] = d["historico_base"] + mes               # +1 mês de histórico a cada mês
        d["comportamento_pagamento"] = rng.choice(COMPORTAMENTOS, n,
                                                  p=[0.286, 0.144, 0.108, 0.118, 0.197, 0.147])  # sem efeito
        d["saldo_final_mes"] = np.clip(np.exp(5.8 + 0.1 * d["z"] + rng.normal(0, 0.55, n)), 0.01, 1200).round(6)
        d["score_latente"] = d["z"] + 0.02 * (mes - 1) + rng.normal(0, 0.40, n)  # choque mensal
        linhas.append(d)
    return pd.concat(linhas, ignore_index=True)


def montar(n_clientes, n_meses, seed, ids, z=None):
    c = gerar_clientes(n_clientes, seed, z)
    return expandir_meses(c, n_meses, seed, ids)


COLUNAS = ["id_cliente", "mes", "idade", "profissao", "salario_anual", "num_contas", "num_cartoes",
           "juros_emprestimo", "num_emprestimos", "dias_atraso", "num_pagamentos_atrasados",
           "num_verificacoes_credito", "mix_credito", "divida_total", "taxa_uso_credito",
           "idade_historico_credito", "investimento_mensal", "comportamento_pagamento",
           "saldo_final_mes", "score_credito", "emprestimo_carro", "emprestimo_casa",
           "emprestimo_pessoal", "emprestimo_credito", "emprestimo_estudantil"]


def gerar(seed=SEED):
    rng = np.random.default_rng(seed + 99)
    ids = rng.choice(np.arange(1_000, 51_000), N_CLIENTES, replace=False)
    df = montar(N_CLIENTES, N_MESES, seed, ids)
    # cortes do score: ~29% Poor, ~53% Standard, ~18% Good (proporções parecidas com o case)
    q_poor, q_good = np.quantile(df["score_latente"], [0.29, 0.82])
    df["score_credito"] = np.where(df["score_latente"] <= q_poor, "Poor",
                                   np.where(df["score_latente"] >= q_good, "Good", "Standard"))
    df = df.sort_values(["id_cliente", "mes"]).reset_index(drop=True)

    # novos clientes (sem score e sem ID): perfis propositalmente variados,
    # do pior ao melhor nível de qualidade de crédito latente
    novos = montar(N_NOVOS, 1, seed + 7, np.arange(N_NOVOS), z=[-1.8, -0.8, 0.0, 0.8, 1.8])
    novos["mes"] = np.random.default_rng(seed + 8).integers(1, N_MESES + 1, N_NOVOS)
    return df[COLUNAS], novos.drop(columns=["id_cliente"])[[c for c in COLUNAS if c not in ("id_cliente", "score_credito")]]


if __name__ == "__main__":
    base, novos = gerar()
    PASTA.mkdir(exist_ok=True)
    base.to_csv(PASTA / "clientes_sintetico.csv", index=False)
    novos.to_csv(PASTA / "novos_clientes_sintetico.csv", index=False)
    print(f"clientes_sintetico.csv: {len(base)} linhas ({base.id_cliente.nunique()} clientes x {N_MESES} meses)")
    print(f"novos_clientes_sintetico.csv: {len(novos)} linhas")
