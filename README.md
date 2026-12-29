<div align="center">

# Pacote de reprodução do TCC

**Seleção de atributos por Hill Climbing na predição de defeitos de software, nos níveis de classe e de commit**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25767734.svg)](https://doi.org/10.5281/zenodo.25767734)
[![Versão](https://img.shields.io/github/v/release/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos?label=vers%C3%A3o)](https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos/releases)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB)](#instalação)
[![Licença: GPL-3.0](https://img.shields.io/badge/licen%C3%A7a-GPL--3.0-blue)](LICENSE)

[Visão geral](#visão-geral-do-experimento) ·
[Instalação](#instalação) ·
[Como reproduzir](#como-reproduzir) ·
[Estrutura](#estrutura) ·
[Dados](#dados) ·
[Como citar](#como-citar) ·
[Licença](#licença)

</div>

Pacote de reprodução do TCC de José Lucas Silva Souza (iCEV, Teresina, 2026), com orientação do
Prof. Me. Mauro José Araújo de Melo. Aqui estão o código do experimento e das análises, o manifesto dos dados,
as partições, o registro de cada busca, as previsões e as tabelas de resultados. O desenho do estudo, os resultados
e a discussão estão no texto do TCC; este arquivo trata da organização do pacote e de como reproduzir a execução.

## Versão final e versão defendida

O pacote guarda duas execuções completas:

- **Versão final (2.0.1), em [`results_final/`](results_final):** é a usada no texto final do TCC. Na defesa, em
  16/12/2026, a banca pediu que as sementes 101, 202, 303, 404 e 505 fossem trocadas por sementes escolhidas com um
  método documentado. As sementes novas foram geradas uma única vez por [`make_seeds.py`](make_seeds.py) e estão em
  [`seeds_final.json`](seeds_final.json). A análise principal e as análises (e), (f) e (g) foram refeitas com elas, e
  foi acrescentada a análise (h), uma busca em grade dos hiperparâmetros. O protocolo foi registrado em
  [`REGISTRO_VERSAO_FINAL.md`](REGISTRO_VERSAO_FINAL.md) antes de qualquer execução (commit `2434312`, de
  18/12/2026), e o que aconteceu em cada execução está em
  [`results_final/RELATORIO_EXECUCAO.md`](results_final/RELATORIO_EXECUCAO.md).
- **Versão defendida (1.2.0), em [`results/`](results):** a execução apresentada na defesa, com as sementes 101 a
  505, mantida sem nenhuma alteração.

Os scripts usam as sementes de `seeds_final.json`. Com a variável de ambiente `TCC_SEMENTES=defendida`, usam as da
versão defendida, só para reproduzi-la.

## Visão geral do experimento

<p align="center">
  <img src="results_final/figures/fig_protocol.png" width="760" alt="Fluxo do protocolo: nos cenários de classes e de commits, a seleção por Hill Climbing é orientada apenas pela validação interna; o subconjunto escolhido é reajustado no desenvolvimento e avaliado uma vez no teste externo.">
  <br>
  <sub>Fluxo do protocolo (Figura 1 do artigo), gerado por <code>figures.py</code>.</sub>
</p>

- **Cenários:** classes de 10 projetos Java (coleção de Jureczko e Madeyski), com um projeto reservado para o teste
  em cada rodada (leave-one-project-out), e 106.674 commits do ApacheJIT, com desenvolvimento até 2016 e teste de
  2017 a 2019.
- **Classificadores:** regressão logística (LR), floresta aleatória (RF) e SVM linear (SVM), cada um treinado com o
  conjunto completo de atributos e com o subconjunto devolvido pela busca.
- **Busca:** Hill Climbing, com o MCC médio de três validações internas como critério; o teste externo não participa
  de nenhuma escolha. Ao todo, 165 buscas (5 sementes) e 330 avaliações externas.
- **Análises complementares:** (e) compara o Hill Climbing com um filtro univariado (teste F) e com a seleção L1;
  (f) refaz, sem limite de orçamento, as 150 buscas do cenário de classes ([`REGISTRO_ANALISE_F.md`](REGISTRO_ANALISE_F.md));
  (g) refaz o cenário de commits sem o identificador `apache/hadoop` ([`ANALISE_G.md`](ANALISE_G.md)); (h), só na
  versão final, ajusta os hiperparâmetros de cada classificador numa grade, sem usar o teste externo, e refaz as
  165 buscas com os modelos ajustados.
- **Outras saídas da versão final, sem treinar nenhum modelo:** curvas ROC a partir das previsões gravadas e a
  contagem de commits com `fix` verdadeiro por identificador e por período.

As tabelas usadas no texto estão em [`results_final/analysis/`](results_final/analysis) e em
[`results_final/tuning/analysis/`](results_final/tuning/analysis), e as figuras, em
[`results_final/figures/`](results_final/figures).

## Instalação

Requer Linux e Python 3.12 ou 3.13 (os scripts de execução leem `/proc/cpuinfo` para registrar o ambiente).

```bash
git clone https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos.git
cd tcc-selecao-atributos-predicao-defeitos
python3.13 -m venv .venv          # ou python3.12
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py           # baixa os dados (cerca de 21 MB) em data/ e confere os hashes
```

## Como reproduzir

Os resultados das duas execuções já estão no repositório. A partir deles, é possível refazer só as análises,
refazer parte das buscas para conferi-las ou repetir a execução inteira.

> [!IMPORTANT]
> Os scripts `run_*.py` gravam, por padrão, em `results/`, a pasta da versão defendida. Para a versão final, passe
> sempre `--out`, como nos comandos abaixo.

### Refazer as tabelas e as figuras

As análises usam os registros gravados, sem repetir as buscas, e terminam em poucos minutos. Versão final:

```bash
python analyze.py results_final
python analyze_posthoc.py results_final
python figures.py results_final
python analyze_alternatives.py results_final
python analyze_convergence.py results_final results_final/convergence
python analyze_nohadoop.py results_final results_final/nohadoop data
python analyze_tuning.py results_final results_final/tuning
python roc_curves.py results_final data
python count_fix.py results_final data
python check_baseline.py results results_final   # linha de base da versão final contra a da defendida
```

Para a versão defendida, os scripts de análise sem argumentos usam `results/`. Os comandos estão no
[README da versão 1.2.0](https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos/blob/v1.2.0/README.md);
para repetir as execuções dela, acrescente `TCC_SEMENTES=defendida` antes de cada `python run_*.py`.

### Conferir parte da execução

Os scripts `run_*.py` aceitam `--out`, que grava a execução em outra pasta. O `run_experiment.py` aceita também
`--scenario`, `--model`, `--seed` e `--fold` (o projeto de teste, como `ant`, no cenário de classes; `temporal`, no de
commits), para rodar só parte das tarefas. Com isso, é possível refazer uma tarefa, em menos de um minuto, e
compará-la com a execução gravada:

```bash
# versão final
python run_experiment.py --out /tmp/reexecucao --scenario classes --fold ant --model LR --seed 816404868 --workers 1
python compare_tasks.py results_final /tmp/reexecucao

# versão defendida
TCC_SEMENTES=defendida python run_experiment.py --out /tmp/reexecucao_defendida --scenario classes --fold ant --model LR --seed 101 --workers 1
python compare_tasks.py results /tmp/reexecucao_defendida
```

O `compare_tasks.py` compara, tarefa por tarefa, o JSON (exceto os tempos) e as previsões, e termina com código 1 se
houver alguma diferença. As conferências feitas na versão final estão descritas em
[`results_final/RELATORIO_EXECUCAO.md`](results_final/RELATORIO_EXECUCAO.md).

### Execução completa da versão final

Comandos de [`REGISTRO_VERSAO_FINAL.md`](REGISTRO_VERSAO_FINAL.md). Os tempos são as horas de CPU medidas na
execução da versão final (Intel Core i3-1005G1, dois processos com uma thread cada); com `--workers 2`, o tempo de
relógio fica perto da metade.

```bash
# Análise principal (cerca de 13 horas de CPU)
python run_experiment.py --out results_final --workers 2

# (g) commits sem apache/hadoop (cerca de 6 horas)
python run_nohadoop.py --out results_final/nohadoop --workers 2

# (e) filtro F e seleção L1 (cerca de 2 horas)
python run_alternatives.py --out results_final/alternatives --workers 2

# (f) classes sem limite de orçamento (cerca de 1,5 hora); o cache da principal é copiado uma única vez, antes da
# primeira execução
mkdir -p results_final/convergence/eval_cache
cp results_final/eval_cache/classes__*.jsonl results_final/convergence/eval_cache/
python run_convergence.py --out results_final/convergence --workers 2

# (h) busca em grade dos hiperparâmetros (cerca de 13 horas)
python run_tuning.py conferencia --principal results_final --out results_final/tuning/conferencia --workers 2
python run_tuning.py ajuste --principal results_final --out results_final/tuning --workers 2
python run_tuning.py projecao --principal results_final --out results_final/tuning --workers 2
python run_tuning.py busca --principal results_final --out results_final/tuning --workers 2
```

Depois de cada execução, rode as análises correspondentes, listadas em
[Refazer as tabelas e as figuras](#refazer-as-tabelas-e-as-figuras).

Cada script grava um JSON por tarefa e um cache por avaliação e pula as tarefas já gravadas, de modo que a execução
pode ser interrompida e retomada. Antes de retomar, rode `python fix_cache.py <pasta>` com a execução parada: ele
descarta uma última linha incompleta do cache. Com os resultados gravados no lugar, não há tarefas a executar; para
recalcular tudo do zero, troque `results_final` por uma pasta nova em todos os comandos.

## Estrutura

### Código

| Arquivo | Função |
|---|---|
| [`run_experiment.py`](run_experiment.py) | Experimento completo. Grava um JSON por tarefa e um cache por avaliação; pode ser interrompido e retomado. Usa as sementes de `seeds_final.json` ou, com `TCC_SEMENTES=defendida`, as da versão defendida. |
| [`make_seeds.py`](make_seeds.py), [`seeds_final.json`](seeds_final.json) | Geração das sementes da versão final, feita uma única vez, e o registro da entropia, das sementes e do método. `run_experiment.py` refaz a derivação a cada execução e para se ela não coincidir. |
| [`analyze.py`](analyze.py) | Análise das questões de pesquisa: QP1, QP2 (Wilcoxon pareado e Holm) e QP3, além da análise de sensibilidade. |
| [`figures.py`](figures.py) | Figuras do artigo (Figura 1, fluxo do protocolo; Figuras 2 e 3, resultados). |
| [`run_alternatives.py`](run_alternatives.py) | Análise (e): filtro univariado (teste F) e seleção embutida (regressão logística L1), sob o mesmo protocolo. |
| [`analyze_alternatives.py`](analyze_alternatives.py) | Comparação entre Hill Climbing, filtro e L1. |
| [`analyze_posthoc.py`](analyze_posthoc.py) | Análises feitas só com os registros gravados: trajetórias e paradas por orçamento, origem da máscara escolhida, ganho interno, Wilcoxon bilateral, estimativa de Hodges-Lehmann com intervalo de confiança e desempenho dos commits sem `apache/hadoop` (saídas em `analysis/posthoc_*.csv`). |
| [`run_convergence.py`](run_convergence.py) | Análise (f): as 150 buscas do cenário de classes sem limite de orçamento (parada apenas em ótimo local). |
| [`analyze_convergence.py`](analyze_convergence.py) | Comparação da análise (f) com a análise principal (saídas em `analysis/convergence_*.csv`). |
| [`run_nohadoop.py`](run_nohadoop.py) | Análise (g): o cenário de commits sem o identificador `apache/hadoop`, retirado do desenvolvimento e do teste. |
| [`analyze_nohadoop.py`](analyze_nohadoop.py) | Comparação da análise (g) com a análise principal e com o recálculo (c) (saídas em `analysis/nohadoop_*.csv`). |
| [`run_tuning.py`](run_tuning.py) | Análise (h): ajuste dos hiperparâmetros na grade, só com as validações internas, e as 165 buscas com os modelos ajustados, nas etapas `conferencia`, `ajuste`, `projecao` e `busca`. |
| [`analyze_tuning.py`](analyze_tuning.py) | Tabelas da análise (h) (saídas em `tuning/analysis/`). |
| [`roc_curves.py`](roc_curves.py) | Curvas ROC a partir das previsões gravadas: curvas médias por cenário, ponto de operação no limiar fixo, MCC do modelo com todos os atributos com os mesmos falsos positivos da seleção (commits) e curvas por projeto das classes, com a conferência das AUC contra os registros das tarefas. |
| [`count_fix.py`](count_fix.py) | Contagem de commits com `fix` e com `buggy` verdadeiros por identificador e por período (desenvolvimento e teste). |
| [`check_baseline.py`](check_baseline.py) | Confere que a linha de base determinística (LR e SVM com todos os atributos) da versão final coincide com a da defendida. |
| [`fix_cache.py`](fix_cache.py) | Prepara o cache de avaliações para retomar uma execução interrompida. |
| [`compare_tasks.py`](compare_tasks.py) | Compara duas execuções tarefa por tarefa (JSON, exceto tempos, e previsões). |
| [`download_data.py`](download_data.py), [`data_manifest.json`](data_manifest.json) | Obtenção dos dados nas fontes originais, com conferência de SHA-256. |

### Documentos

| Arquivo | Conteúdo |
|---|---|
| [`REGISTRO_VERSAO_FINAL.md`](REGISTRO_VERSAO_FINAL.md) | Registro da versão final, feito antes das execuções: sementes, execuções, protocolo da análise (h) e o que será reportado. |
| [`results_final/RELATORIO_EXECUCAO.md`](results_final/RELATORIO_EXECUCAO.md) | Relatório das execuções da versão final: ambiente, comandos, horários, interrupções, conferências e desvios do registro. |
| [`REGISTRO_ANALISE_F.md`](REGISTRO_ANALISE_F.md) | Registro da análise (f), feito antes da execução, e o relato da execução na versão defendida. |
| [`ANALISE_G.md`](ANALISE_G.md) | Descrição da análise (g), com o histórico da execução e a conferência na versão defendida. |

### Resultados da versão final

| Caminho | Conteúdo |
|---|---|
| [`results_final/tasks/`](results_final/tasks) | Um JSON por (cenário, rodada, modelo, semente): subconjunto escolhido, trajetórias, rastro da busca e métricas externas. |
| [`results_final/eval_cache/`](results_final/eval_cache) | Cada avaliação de candidato: MCC em cada divisão interna e tempo. |
| [`results_final/predictions/`](results_final/predictions) | Previsões e escores no teste externo, com e sem seleção. |
| [`results_final/analysis/`](results_final/analysis) | Tabelas usadas no texto, inclusive `roc_curves.csv`, `roc_auc_check.csv`, `roc_operating_points.csv`, `roc_full_at_selection_fp.csv`, `roc_curves_classes_by_project.csv` e `fix_by_identifier_period.csv`. |
| [`results_final/figures/`](results_final/figures) | Figuras, inclusive as curvas ROC (`fig_roc.png` e, por projeto das classes, `fig_roc_classes_LR.png`, `fig_roc_classes_RF.png` e `fig_roc_classes_SVM.png`). |
| [`results_final/environment.json`](results_final/environment.json), [`results_final/run.log`](results_final/run.log) | Ambiente e registro da execução. |
| [`results_final/check_baseline.txt`](results_final/check_baseline.txt) | Saída de `check_baseline.py`. |
| [`results_final/alternatives/`](results_final/alternatives) | Resultados da análise (e). |
| [`results_final/convergence/`](results_final/convergence) | Resultados da análise (f). |
| [`results_final/nohadoop/`](results_final/nohadoop) | Resultados da análise (g). |
| [`results_final/tuning/`](results_final/tuning) | Resultados da análise (h): avaliações do ajuste (`ajuste/`), configurações escolhidas (`choices.csv`), conferência da configuração padrão (`check_padrao.csv`, `conferencia/`), projeção do tempo (`projecao.json`), caches reaproveitados (`cache_reaproveitado.csv`), tarefas, previsões e tabelas (`analysis/`). |

As partições não dependem da semente e são as de [`results/partitions.csv`](results/partitions.csv).

### Resultados da versão defendida

| Caminho | Conteúdo |
|---|---|
| [`results/`](results) | Mesma organização de `results_final/` (tarefas, cache, previsões, tabelas, figuras, ambiente e registro), com as partições em `partitions.csv`. |
| [`results/alternatives/`](results/alternatives), [`results/convergence/`](results/convergence), [`results/nohadoop/`](results/nohadoop) | Resultados das análises (e), (f) e (g); em `nohadoop/conferencia/`, o ambiente e a comparação da reexecução. |

## Dados

Os arquivos de dados **não** são redistribuídos aqui; `download_data.py` os obtém das fontes e os grava em `data/`:

- Classes: coleção de Jureczko e Madeyski, pelo espelho [klainfo/DefectData](https://github.com/klainfo/DefectData)
  (revisão fixada no manifesto).
- Commits: ApacheJIT v2 (Keshavarz e Nagappan, 2022; [Zenodo 5907847](https://zenodo.org/records/5907847)), pelo
  repositório dos autores [hosseinkshvrz/apachejit](https://github.com/hosseinkshvrz/apachejit). Os arquivos são
  idênticos, por SHA-256, aos do pacote do Zenodo.

Ao usar os dados, cite os autores originais:

- JURECZKO, M.; MADEYSKI, L. Towards identifying software project clusters with regard to defect prediction. PROMISE 2010.
- KESHAVARZ, H.; NAGAPPAN, M. ApacheJIT: a large dataset for just-in-time defect prediction. MSR 2022.

## Como citar

Versão 2.0.1, a versão final do TCC: [10.5281/zenodo.25767734](https://doi.org/10.5281/zenodo.25767734).
Versão 1.2.0, apresentada na defesa: [10.5281/zenodo.24295861](https://doi.org/10.5281/zenodo.24295861).
Para citar sem fixar uma versão, use o DOI conceito [10.5281/zenodo.24258042](https://doi.org/10.5281/zenodo.24258042),
que sempre aponta para a versão mais recente. A página de cada versão no Zenodo traz a referência completa e
permite exportá-la em vários formatos.

| Versão | DOI | Mudanças |
|---|---|---|
| [2.0.1](https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos/releases/tag/v2.0.1) | [10.5281/zenodo.25767734](https://doi.org/10.5281/zenodo.25767734) | Versão final do TCC: acrescentou às curvas ROC o ponto de operação no limiar fixo, o MCC do modelo completo com os falsos positivos da seleção e as curvas por projeto das classes. |
| [2.0.0](https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos/releases/tag/v2.0.0) | [10.5281/zenodo.25755992](https://doi.org/10.5281/zenodo.25755992) | Sementes geradas por método documentado, análise principal e análises (e) a (g) refeitas em `results_final/`, análise (h), curvas ROC e contagem de `fix`. |
| [1.2.0](https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos/releases/tag/v1.2.0) | [10.5281/zenodo.24295861](https://doi.org/10.5281/zenodo.24295861) | Acrescentou a análise a posteriori (g). Versão apresentada na defesa. |
| [1.1.0](https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos/releases/tag/v1.1.0) | [10.5281/zenodo.24295160](https://doi.org/10.5281/zenodo.24295160) | Acrescentou a análise a posteriori (f). |
| [1.0.0](https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos/releases/tag/v1.0.0) | [10.5281/zenodo.24258043](https://doi.org/10.5281/zenodo.24258043) | Primeira versão publicada. |

## Problemas e sugestões

Problemas para reproduzir a execução, erros no código ou na documentação e dúvidas podem ser relatados nas
[issues](https://github.com/lucasrbsouza/tcc-selecao-atributos-predicao-defeitos/issues) do repositório. Ao relatar
um problema, informe o comando usado, a versão do Python e a mensagem de erro.

## Licença

O código deste repositório é distribuído sob a [GNU General Public License v3.0](LICENSE). Copyright (C) 2026
José Lucas Silva Souza. Os dados das bases não fazem parte do repositório e seguem as condições de uso de seus autores.
