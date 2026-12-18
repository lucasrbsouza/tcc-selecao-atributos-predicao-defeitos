# Registro da versão final: sementes novas, reexecuções e análise (h)

Registrado em 18/12/2026, antes de qualquer execução com as sementes novas. Este arquivo, `seeds_final.json` e o
código descrito abaixo entram no mesmo commit, e a data desse commit no GitHub marca o registro. O arquivo fixa o que
será executado e o que será reportado, para que os resultados entrem no TCC sejam quais forem.

## Motivação

- Na defesa, em 16/12/2026, a banca pediu que as sementes 101, 202, 303, 404 e 505, usadas na versão defendida
  (v1.2.0), fossem trocadas por sementes escolhidas com um método documentado. O motivo da troca é ter esse método
  documentado e verificável.
- O autor acrescenta, com a concordância do orientador, a análise (h): uma busca em grade dos hiperparâmetros dos
  classificadores, descrita abaixo.
- A decisão de refazer as execuções foi tomada com os resultados da versão defendida já conhecidos.

## Sementes

- São geradas uma única vez por `make_seeds.py`. `numpy.random.SeedSequence()`, chamado sem argumento, lê 128 bits
  de entropia do sistema operacional. Cada uma das cinco sementes é o primeiro inteiro sem sinal de 32 bits de um dos
  cinco filhos da sequência (`spawn(5)`).
- `seeds_final.json` guarda a entropia (como texto), as sementes, o método, a data e as versões de Python e NumPy.
- A cada execução, `run_experiment.py` refaz a derivação a partir da entropia gravada e para se o resultado não
  coincidir com as sementes do arquivo.
- Vetor de teste da derivação: a entropia fictícia 12345678901234567890 dá as sementes 43810845, 165732939,
  1482739738, 3875596066 e 636904978.
- As sementes da versão defendida continuam acessíveis com `TCC_SEMENTES=defendida`, só para reproduzir aquela
  versão. Sem essa variável, ou com `TCC_SEMENTES=final`, os scripts usam as sementes de `seeds_final.json`.

## O que muda e o que não muda

- **Análise principal:** muda só o conjunto de sementes. Continuam os mesmos:
  - os dados, as partições externas e internas e a configuração dos classificadores;
  - as três inicializações por busca;
  - o orçamento de 100 candidatos novos por trajetória;
  - o critério (MCC médio nas três validações internas) e a regra de desempate;
  - o reajuste no desenvolvimento e a avaliação única no teste externo.
- **Código:** em `run_experiment.py`, só a definição de `SEEDS` foi trocada. `run_convergence.py`,
  `run_nohadoop.py` e `run_alternatives.py` não mudam e leem as sementes de `run_experiment.py`.
- **Análises (a) a (g):** usam os mesmos scripts da versão defendida. A única mudança é que
  `analyze_alternatives.py` passou a receber a pasta de resultados como argumento.
- **Scripts novos de apoio:**
  - `check_baseline.py` confere a linha de base;
  - `fix_cache.py` prepara o cache para retomar uma execução interrompida.
- **Análise (h):** é nova. Seu código será escrito depois das análises (a) a (g), para que estas rodem com o código
  da versão defendida mais a troca de sementes. O protocolo dela fica fixado aqui.

## Onde e como roda

- **Onde:** na máquina do autor. O ambiente (sistema, processador, versões de Python e dos pacotes, número de
  processos e sementes) é gravado no `environment.json` de cada pasta de resultados. O script da análise (e) não
  grava esse arquivo; para ela, o ambiente fica no relatório de execução.
- **Conferência do ambiente:** antes deste registro, três tarefas da versão defendida foram refeitas nesta máquina,
  com a semente 101 e o código original, e coincidiram bit a bit com `results/`:
  - regressão logística e floresta aleatória em classes, rodada ant;
  - SVM linear em commits.
- **Pastas:** `results/`, da versão defendida, não é alterada. Os resultados novos ficam em `results_final/`, no
  ramo `versao-final`.
- **Versões:** Python 3.13, com os pacotes nas versões de `requirements.txt`, num ambiente virtual próprio.
  Cada processo usa uma thread.
- **Processos:** `N` é o número de processos. Ele não altera os resultados: cada tarefa é independente e grava os
  próprios arquivos.
- **Registro:** cada execução roda em segundo plano, com `nohup`, e grava um `run.log` na pasta de saída.
- **Interrupções:** uma execução interrompida é retomada com o mesmo comando, depois de `python fix_cache.py
  <pasta>`. Cada interrupção é anotada no relatório de execução. Duas execuções nunca gravam ao mesmo tempo na mesma pasta.

## Execuções

### Análise principal (165 tarefas)

```bash
mkdir -p results_final
nohup env TCC_SEMENTES=final python run_experiment.py --out results_final --workers N >> results_final/run.log 2>&1 &
python check_baseline.py results results_final
python analyze.py results_final
python analyze_posthoc.py results_final
python figures.py results_final
```

A etapa só é dada como concluída se:

- houver 165 tarefas e 165 arquivos de previsões, e o mesmo comando de execução informar "0 a executar";
- todas as tarefas tiverem zero avisos;
- nenhuma tarefa tiver resultado degenerado no nível principal, em `full` e em `hc`. Dentro de `by_group`,
  `apache/hadoop` é degenerado por não ter positivos;
- `check_baseline.py` passar. A regressão logística e a SVM linear são determinísticas, então, com todos os
  atributos, cada semente nova tem de reproduzir a semente 101 da versão defendida nas 22 combinações de cenário,
  rodada e classificador, num total de 110 comparações. Exige-se igualdade nas métricas, nas previsões e no MCC de
  validação, e aceita-se diferença de até 1e-9 nos escores;
- o `environment.json` trouxer as sementes de `seeds_final.json`.

As análises (a) a (d) saem de `analyze.py` e `analyze_posthoc.py`.

### Análise (g): commits sem `apache/hadoop` (15 tarefas)

```bash
mkdir -p results_final/nohadoop
nohup env TCC_SEMENTES=final python run_nohadoop.py --out results_final/nohadoop --workers N >> results_final/nohadoop/run.log 2>&1 &
python analyze_nohadoop.py results_final results_final/nohadoop data
```

### Análise (e): filtro F e seleção L1 (165 tarefas)

```bash
mkdir -p results_final/alternatives
nohup env TCC_SEMENTES=final python run_alternatives.py --out results_final/alternatives --workers N >> results_final/alternatives/run.log 2>&1 &
python analyze_alternatives.py results_final
```

### Análise (f): classes sem limite de orçamento (150 tarefas)

```bash
mkdir -p results_final/convergence/eval_cache
cp results_final/eval_cache/classes__*.jsonl results_final/convergence/eval_cache/
nohup env TCC_SEMENTES=final python run_convergence.py --out results_final/convergence --workers N >> results_final/convergence/run.log 2>&1 &
python analyze_convergence.py results_final results_final/convergence
```

- **Por que o cache pode ser copiado:** a avaliação de uma máscara (MCC médio nas três validações internas) depende
  só do cenário, da rodada, do classificador, da semente e da máscara. Ela não depende do orçamento. Por isso, as
  avaliações da análise principal valem para a (f), e o cache delas é copiado antes da execução.
- **Quando copiar:** uma única vez, antes da primeira execução. Numa retomada, a cópia apagaria avaliações novas.
- **Efeito na conferência:** a primeira parte da conferência de `analyze_convergence.py` verifica se as avaliações
  da principal reaparecem com o mesmo valor. Com o cache copiado, essa parte passa por construção. As demais partes
  continuam valendo: as trajetórias que já convergiam devem terminar no mesmo ponto, e a linha de base deve ser
  igual.

## Análise (h): busca em grade dos hiperparâmetros

### Grade

| Modelo | Configurações, na ordem de desempate (da mais simples para a mais complexa) |
|---|---|
| Regressão logística e SVM linear | C = 0,01; 0,1; 1; 10; 100 |
| Floresta aleatória (`n_estimators=100`) | (`min_samples_leaf`=5, `max_features`='sqrt'); (5, 0,5); (1, 'sqrt'); (1, 0,5) |

- Todo o resto fica igual ao `make_model` da versão defendida.
- `max_features='log2'` ficou de fora porque, com 20 e com 12 atributos, dá o mesmo número que `'sqrt'`.
- As configurações padrão da versão defendida são C = 1 e (1, 'sqrt').

### Protocolo

1. **Ajuste.**
   - **O que se calcula:** em cada rodada, só no desenvolvimento e com todos os atributos, o MCC médio de cada
     configuração nas mesmas três validações internas da busca.
   - **Escolha:** fica a configuração de maior MCC médio. Em empate (diferença de até 1e-12), fica a primeira na
     ordem da tabela.
   - **Regressão logística e SVM linear:** o ajuste é feito uma vez por rodada e vale para as cinco sementes.
   - **Floresta aleatória:** o ajuste é feito por rodada e semente.
   - **O teste externo nunca participa da escolha.**
2. **Busca.**
   - O Hill Climbing roda como na análise principal, com os hiperparâmetros da rodada fixos: mesmas sementes,
     inicializações, orçamento de 100 candidatos novos por trajetória, critério e desempate.
   - A linha de base é o modelo ajustado, com todos os atributos.
   - Os dois tratamentos são reajustados no desenvolvimento e avaliados uma única vez no teste externo.
3. **Reaproveitamento de cache.**
   - Quando a configuração escolhida é a padrão (C = 1, ou (1, 'sqrt') na floresta), as avaliações são idênticas às
     da análise principal. Nesse caso, o cache da mesma tarefa em `results_final/eval_cache/` pode ser copiado.
   - As tarefas em que isso ocorrer serão listadas no relatório de execução.
4. **Variante reduzida, só para a floresta aleatória.**
   - **Quando usar:** só se, depois do passo 1, a projeção indicar que o cálculo não termina até 05/01/2027.
   - **Base da projeção:** os tempos medidos no passo 1 e o número de processos `N`, nunca os resultados. Para a
     busca de cada tarefa, a projeção supõe o limite do orçamento, de 300 avaliações (três trajetórias de até 100
     candidatos novos), com o tempo de avaliação medido no passo 1 para a configuração escolhida na tarefa.
   - **Como fica a floresta nessa variante:** ela não refaz a busca. Para cada tarefa da análise principal:
     1. os hiperparâmetros são ajustados, nas mesmas três validações internas, separadamente com todos os
        atributos e com a máscara já escolhida na análise principal;
     2. cada tratamento é reajustado no desenvolvimento com a sua configuração;
     3. cada tratamento é avaliado uma única vez no teste externo.
   - A regressão logística e a SVM linear seguem sempre a variante completa.
   - A variante usada e a projeção que a justificou serão registradas no relatório de execução.
5. **Avisos.** Avisos de não convergência (por exemplo, com C = 100) são contados e relatados. `max_iter` não é
   alterado.

### Código e conferência

- `run_experiment.py`: `make_model`, `fit_predict` e `run_task` passam a aceitar um argumento `params` opcional.
  Sem ele, o comportamento é idêntico ao atual.
- `run_tuning.py` (novo) grava em `results_final/tuning/`:
  - `choices.csv`, com uma linha por configuração avaliada no ajuste (110 linhas da regressão logística e da SVM
    linear e 220 da floresta aleatória);
  - `tasks/`, `eval_cache/`, `predictions/` e `environment.json`, no formato da análise principal, com os
    parâmetros no JSON de cada tarefa.
  - O ajuste e a busca podem rodar separadamente, e a execução pode ser retomada. Se uma tarefa for retomada com
    parâmetros diferentes dos gravados, a execução para com erro.
- **Conferência:** com os parâmetros padrão, três tarefas têm de reproduzir as de `results_final` pela mesma regra
  da conferência do ambiente. São uma por classificador, cobrindo os dois cenários.
- Esperado na variante completa: 165 tarefas.

### O que será reportado

`analyze_tuning.py` grava em `results_final/tuning/analysis/`, com as mesmas regras de `analyze.py` e
`analyze_nohadoop.py`:

1. as configurações escolhidas, por cenário e classificador;
2. o efeito do ajuste na linha de base: MCC do modelo ajustado menos o do modelo padrão no teste, por unidade
   (projeto nas classes, família nos commits);
3. o ΔMCC da seleção com os modelos ajustados, por unidade, com a média das cinco sementes:
   - mediana, quartis e número de diferenças positivas e negativas;
   - teste de Wilcoxon pareado unilateral para ganho, com correção de Holm sobre os três classificadores;
   - correlação bisserial de postos pareada;
   - estimativa de Hodges-Lehmann com intervalo de confiança de 95%;
4. o ΔF1 e o ΔAUC-ROC, o número de atributos e a redução;
5. o ganho na validação interna e o ganho no teste.

## Outras saídas, sem treinar nenhum modelo

Serão feitas depois das execuções, só com o que já estiver gravado:

- curvas ROC a partir dos escores gravados em `predictions/`;
- contagem de commits com `fix` verdadeiro por identificador e por período.

## Compromisso

Todos os resultados das execuções acima serão reportados no TCC e arquivados neste repositório, no ramo
`versao-final`, em `results_final/`. Isso vale seja qual for o resultado, inclusive quando ele contrariar o da
versão defendida.

As interrupções, os avisos, as falhas e qualquer desvio deste registro serão descritos em
`results_final/RELATORIO_EXECUCAO.md`.
