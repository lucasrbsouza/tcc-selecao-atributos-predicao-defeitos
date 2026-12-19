# Relatório de execução da versão final

Registro factual das execuções feitas para a versão final, conforme o protocolo de
`REGISTRO_VERSAO_FINAL.md`. Não traz interpretação dos resultados.

Horários no fuso de Brasília (-03:00). "Horas de CPU" é a soma do campo
`total_seconds` das tarefas (cada tarefa roda num único processo, com
`thread_limit` 1).

## 1. Máquina e ambiente

| Item | Valor |
|---|---|
| Sistema | Fedora Linux 44 (KDE), kernel 7.3.6-200.fc44.x86_64, glibc 2.43 |
| Processador | Intel Core i3-1005G1 @ 1,20 GHz (turbo até 3,4 GHz) |
| Núcleos | 2 físicos, 4 lógicos (1 soquete, 2 threads por núcleo) |
| Memória | 19 GiB |
| N (processos) | 1 no início da análise principal; 2 em todo o resto (ver seção 3) |
| Python | 3.13.13 (instalado pelo uv; a versão defendida usou 3.13.16) |
| Pacotes | numpy 2.3.5, pandas 2.2.3, scikit-learn 1.7.2, scipy 1.16.3, joblib 1.5.2, threadpoolctl 3.6.0, matplotlib 3.11.2, pillow 13.0.0 (todos iguais a `requirements.txt`) |
| BLAS do numpy | scipy-openblas 0.3.30 (`DYNAMIC_ARCH`, Haswell) |
| pip | 26.3.1 (atualizado no `.venv`; não consta de `requirements.txt`) |
| git | 2.56.1 |

O `environment.json` da análise principal, de (g), de (f) e de (h) registra
Python 3.13.13, as versões acima, `workers` 2, `thread_limit` 1, orçamento 100 por
trajetória e as sementes de `seeds_final.json`. `run_alternatives.py` (análise e)
não grava `environment.json`; rodou na mesma máquina, no mesmo `.venv`, com N=2 e
as sementes de `seeds_final.json`.

Todas as execuções longas rodaram desligadas da sessão (`setsid nohup`) e dentro de
`systemd-inhibit --what=sleep:idle --mode=block`, que só impede a suspensão
automática. Os comandos abaixo omitem esse prefixo.

## 2. Sementes e commit de registro

- Gerador: `make_seeds.py`, executado uma única vez, em 2026-12-18 11:41:39.
- Método: `numpy.random.SeedSequence()` sem argumento (128 bits de entropia do
  sistema operacional); sementes = `generate_state(1, dtype=np.uint32)` de cada um
  dos 5 filhos de `spawn(5)`.
- Entropia: `154058299139202740450425451780224458506`
- Sementes: 816404868, 4243663886, 3421842211, 3782077083, 2584100470
- Commit de registro no `main`: `24343120d99d36cfd3024866c0a26323082a2214`,
  2026-12-18 11:41:45 -0300, autor `lucasrbsouza`, com `seeds_final.json`,
  `REGISTRO_VERSAO_FINAL.md`, `make_seeds.py`, `check_baseline.py`, `fix_cache.py`
  e as alterações de `run_experiment.py` e `analyze_alternatives.py`.
- Push: registrado pelo GitHub em 2026-12-18T14:41:51Z (11:41:51 -0300). A primeira
  execução com as sementes novas começou depois, às 11:42:27.
- Ramo `versao-final` criado a partir desse commit.

## 3. Execuções

| Execução | Comando | Início | Fim (última tarefa) | Tarefas | Horas de CPU |
|---|---|---|---|---|---|
| Conferência do ambiente (seção 3), código original | `python run_experiment.py --out conferencia ... --seed 101 --workers 1` (3 tarefas) | 18/12 10:52:12 | 18/12 11:01:11 | 3 | — |
| Principal | `TCC_SEMENTES=final python run_experiment.py --out results_final --workers 1`, depois `--workers 2` | 18/12 11:42:27 | 18/12 19:23:08 | 165 | 12,913 |
| (g) commits sem apache/hadoop | `TCC_SEMENTES=final python run_nohadoop.py --out results_final/nohadoop --workers 2` | 18/12 19:27:43 | 18/12 22:37:47 | 15 | 6,090 |
| (e) filtro F e L1 | `TCC_SEMENTES=final python run_alternatives.py --out results_final/alternatives --workers 2` | 18/12 22:38:58 | 18/12 23:32:52 | 165 | 1,796 |
| (f) classes sem limite de orçamento | `TCC_SEMENTES=final python run_convergence.py --out results_final/convergence --workers 2` | 18/12 23:35:15 | 19/12 00:18:56 | 150 | 1,431 |
| (h) conferência dos parâmetros padrão | `TCC_SEMENTES=final python run_tuning.py conferencia --principal results_final --out results_final/tuning/conferencia --workers 2` | 19/12 12:48:34 | 19/12 12:55:28 | 3 | 0,135 |
| (h) ajuste | `TCC_SEMENTES=final python run_tuning.py ajuste --principal results_final --out results_final/tuning --workers 2` | 19/12 12:56:00 | 19/12 13:10:13 | 330 configurações | 0,472 |
| (h) projeção | `TCC_SEMENTES=final python run_tuning.py projecao --principal results_final --out results_final/tuning --workers 2` | 19/12 13:10:26 | 19/12 13:10:26 | — | — |
| (h) busca | `TCC_SEMENTES=final python run_tuning.py busca --principal results_final --out results_final/tuning --workers 2` | 19/12 13:10:32 | 19/12 19:52:07 | 165 | 13,384 |

Análises sem treino de modelo, depois de cada execução:

- principal: `python check_baseline.py results results_final`, `python analyze.py results_final`,
  `python analyze_posthoc.py results_final`, `python figures.py results_final`;
- (g): `python analyze_nohadoop.py results_final results_final/nohadoop data`;
- (e): `python analyze_alternatives.py results_final`;
- (f): `python analyze_convergence.py results_final results_final/convergence`;
- (h): `python analyze_tuning.py results_final results_final/tuning`.

### Interrupções e retomadas

- Análise principal, 2026-12-18 14:01:09: interrompida a pedido do autor, para trocar
  de N=1 para N=2. Havia 2 tarefas concluídas (florestas de commits). Os processos do
  grupo da execução foram encerrados com SIGTERM; nenhum processo restou.
  `python fix_cache.py results_final` examinou 3 arquivos e não corrigiu nenhum. A
  retomada, às 14:01:18, com o mesmo comando e `--workers 2`, informou "165 tarefas;
  2 já concluídas; 163 a executar". A terceira floresta de commits reaproveitou 11
  avaliações do cache; o tempo gasto nelas antes da interrupção não está nas 12,913 h.
- Nenhuma outra execução foi interrompida.

### Conferência de "0 a executar"

O mesmo comando de cada execução foi repetido depois do fim e informou 0 a executar:
principal (165/165, 19:26:46), (g) (15/15, 22:38:20), (e) (165/165, 23:34:55),
(f) (150/150, 2026-12-19 00:20:51), (h) busca (165/165, 2026-12-19 20:01:14). As
saídas estão nos respectivos `run.log`.

## 4. Conferências

| Conferência | Resultado | Maior diferença nos escores |
|---|---|---|
| Seção 3: `compare_tasks.py results conferencia` (LR/ant, RF/ant, SVM/commits, semente 101) | 3 tarefas idênticas (exceto tempos), código 0 | 0 |
| Teste do código novo com `TCC_SEMENTES=defendida` (LR/ant/101), numa cópia fora do repositório | idêntica à de `results/` (exceto tempos) | 0 |
| Principal: tarefas e previsões | 165 e 165; `n_warnings` 0 em todas; `degenerate` falso em `full` e `hc` em todas | — |
| Principal: `check_baseline.py results results_final` | 110 comparações esperadas, 110 feitas, 0 falhas, 0 ausentes | 0 (`full_score`) |
| Principal: `environment.json` | sementes iguais às de `seeds_final.json` | — |
| Principal: `results_final/analysis/` | 22 CSV; 3 figuras em `results_final/figures/` | — |
| (g) | 15 tarefas e 15 previsões; avisos 0; nenhuma degenerada; sementes certas; verificação interna do `analyze_nohadoop.py` (15 tarefas com 24.690 registros de teste cada) passou; 8 CSV | — |
| (e) | 165 tarefas (50 por modelo em classes, 5 por modelo em commits); avisos 0; nenhuma degenerada no teste; só sementes novas; 9 CSV | — |
| (f) | 150 tarefas e 150 previsões; conferência do `analyze_convergence.py`: nenhuma ausente, diferença máxima 0, trajetórias já convergidas terminam iguais, todas param em ótimo local, avisos 0; 9 CSV | 0 (por construção, pela cópia do cache) |
| (h) conferência: parâmetros padrão contra `results_final` (classes/ant/LR, classes/ant/RF, commits/temporal/SVM, semente 816404868) | 3 iguais (exceto tempos e `params`), 0 reprovadas | 0 |
| (h) `check_padrao.csv`: a configuração padrão no ajuste reproduz o `validation_mcc_full` e as divisões da principal | 165 comparações, 0 falhas | — |
| (h) busca | 165 tarefas e 165 previsões; `n_warnings` 0 em todas; nenhuma degenerada em `full` e `hc`; `params` de cada tarefa iguais à escolha do ajuste; sementes certas; 11 CSV em `results_final/tuning/analysis/` | — |

`git status --porcelain results/` saiu vazio ao fim de cada etapa.

## 5. Análise (h)

- **Variante:** completa. A projeção (`results_final/tuning/projecao.json`) usou só os
  tempos medidos no ajuste e N=2: 300 avaliações por tarefa vezes o tempo da
  configuração escolhida. Resultado: 29,24 h de CPU (LR 0,537; RF 28,053; SVM 0,650),
  maior tarefa 5,62 h, 20,24 h de relógio, fim previsto em 2026-12-20 09:24, antes do
  prazo de 2027-01-05. A busca levou 401,6 min de relógio (13,384 h de CPU).
- **Avisos de não convergência:** 0 no ajuste (330 configurações, inclusive C = 100) e
  0 na busca. `max_iter` não foi alterado.
- **Cache reaproveitado** (configuração escolhida igual à padrão; lista em
  `results_final/tuning/cache_reaproveitado.csv`), 20 tarefas, todas em classes:
  - LR, C = 1: camel e synapse, nas 5 sementes;
  - SVM, C = 1: velocity e xalan, nas 5 sementes.
  - Nenhuma floresta escolheu a configuração padrão; nenhum cache de RF foi copiado.
  - Essas 20 tarefas têm busca de cerca de 0 s, porque todas as avaliações vieram do
    cache; as 13,384 h não incluem o tempo original dessas avaliações.

## 6. O que saiu diferente do roteiro

1. Python 3.13.13 em vez de 3.13.16: o uv não oferecia versão mais nova da série 3.13.
   Os pacotes são os de `requirements.txt`.
2. `pip` atualizado dentro do `.venv` (26.3.1).
3. Todas as execuções longas rodaram dentro de `systemd-inhibit --what=sleep:idle`.
4. A análise principal começou com N=1 e foi interrompida e retomada com N=2 (seção 3).
5. Linhas iniciadas por `###` foram acrescentadas aos `run.log` para marcar início,
   interrupção, retomada, cópia de cache e conferência; os comandos repetidos para
   conferir "0 a executar" também gravaram sua saída nos `run.log`.
6. No teste do código da (h), feito numa cópia fora do repositório com
   `TCC_SEMENTES=defendida`, o ajuste dos lineares de classes/ant e de commits foi
   calculado antes da execução final. LR e SVM não dependem da semente, então essas
   escolhas eram as mesmas da execução final. A regra de escolha já estava fixada no
   registro e nada foi alterado.
7. Além do roteiro, `run_tuning.py ajuste` confere a configuração padrão contra a
   principal (`check_padrao.csv`), e `busca` recusa rodar se essa conferência falhar.
8. A pasta `conferencia/` da seção 3 não foi para o git, como pede o roteiro; sua saída
   e seu `environment.json` (Python 3.13.13, `workers` 1, sementes 101 a 505) estão
   resumidos acima. A pasta `results_final/tuning/conferencia/` da (h) foi para o git.

Nenhuma execução falhou. Nenhum resultado foi descartado ou refeito.

## 7. Commits no ramo `versao-final`

| Commit | Data | Conteúdo |
|---|---|---|
| `0d9acec` | 2026-12-18 19:27:24 | resultados da análise principal |
| `38da7db` | 2026-12-18 22:38:39 | resultados da análise (g) |
| `c09c358` | 2026-12-18 23:35:02 | resultados da análise (e) |
| `839d682` | 2026-12-19 00:21:04 | resultados da análise (f) |
| `745621b` | 2026-12-19 12:48:27 | código da análise (h) |
| `553ec3b` | 2026-12-19 20:02:03 | resultados da análise (h) |
