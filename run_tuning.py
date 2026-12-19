"""Análise (h): busca em grade dos hiperparâmetros, com o protocolo de REGISTRO_VERSAO_FINAL.md.

Etapas, que rodam separadamente e podem ser retomadas (cada uma pula o que já está gravado):

  ajuste       Passo 1. Em cada rodada, só no desenvolvimento e com todos os atributos, calcula o MCC médio de
               cada configuração da grade nas mesmas três validações internas da busca. Regressão logística e
               SVM linear: uma vez por rodada, valendo para as cinco sementes (os dois são determinísticos; o
               random_state, que não tem efeito neles, é a primeira semente). Floresta: por rodada e semente.
               Grava uma avaliação por arquivo em <out>/ajuste/ e, com o ajuste completo, <out>/choices.csv e
               <out>/check_padrao.csv. Este confere que a configuração padrão reproduz o MCC de validação da
               análise principal; se não reproduzir, a etapa termina com código 1.
  projecao     Projeção do tempo da busca, feita só com os tempos medidos no ajuste e com --workers: cada busca
               com o limite do orçamento (300 avaliações) vezes o tempo de avaliação da configuração escolhida
               na tarefa. Diz qual variante o registro manda usar e grava <out>/projecao.json.
  busca        Passo 2, variante completa. Hill Climbing de run_experiment.run_task com os hiperparâmetros
               escolhidos fixos. Quando a escolha é a configuração padrão, copia antes o cache da mesma tarefa
               da análise principal (só se a tarefa ainda não tiver cache) e anota em
               <out>/cache_reaproveitado.csv. Os parâmetros de cada tarefa ficam em <out>/params/; numa
               retomada com parâmetros diferentes dos gravados, a etapa para com erro.
  conferencia  Três tarefas (uma por classificador, nos dois cenários) com os parâmetros padrão passados
               explicitamente e sem cache copiado, comparadas com as da análise principal pela regra da
               conferência do ambiente. Grava <out>/compare.txt; termina com código 1 se a regra não passar.

Uso (a pasta de saída e a da análise principal são sempre explícitas):
  TCC_SEMENTES=final python run_tuning.py ajuste      --principal results_final --out results_final/tuning --workers N
  TCC_SEMENTES=final python run_tuning.py projecao    --principal results_final --out results_final/tuning --workers N
  TCC_SEMENTES=final python run_tuning.py busca       --principal results_final --out results_final/tuning --workers N
  TCC_SEMENTES=final python run_tuning.py conferencia --principal results_final --out results_final/tuning/conferencia --workers N
Os filtros --scenario, --fold, --model e --seed restringem as etapas ajuste, projecao e busca.
"""
import argparse, csv, json, os, platform, shutil, sys, time
from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiment as RE

# Ordem de desempate: da configuração mais simples para a mais complexa.
GRADE = {
    'LR': [{'C': 0.01}, {'C': 0.1}, {'C': 1}, {'C': 10}, {'C': 100}],
    'SVM': [{'C': 0.01}, {'C': 0.1}, {'C': 1}, {'C': 10}, {'C': 100}],
    'RF': [{'min_samples_leaf': 5, 'max_features': 'sqrt'}, {'min_samples_leaf': 5, 'max_features': 0.5},
           {'min_samples_leaf': 1, 'max_features': 'sqrt'}, {'min_samples_leaf': 1, 'max_features': 0.5}],
}
LINEARES = ('LR', 'SVM')
BUDGET = 100                       # candidatos novos por trajetória, como na análise principal
AVALIACOES_POR_BUSCA = 3 * BUDGET  # limite do orçamento: três trajetórias
PRAZO = datetime(2027, 1, 5)       # o cálculo tem de terminar até esta data
CONFERENCIA = [('classes', 'ant', 'LR'), ('classes', 'ant', 'RF'), ('commits', 'temporal', 'SVM')]
CUSTO = {('commits', 'RF'): 0, ('classes', 'RF'): 1, ('commits', 'LR'): 2, ('commits', 'SVM'): 2}
for _m in RE.MODELS:
    assert RE.PARAMS_PADRAO[_m] in GRADE[_m], _m


def rodadas():
    return [('classes', p) for p in RE.VERSIONS] + [('commits', 'temporal')]


def chave(s, f, m, seed):
    """Grupo do ajuste: os lineares não dependem da semente."""
    return (s, f, m, None if m in LINEARES else seed)


def nome_ajuste(s, f, m, seed, k):
    return f'{s}__{f}__{m}__{"todas" if seed is None else seed}__{k + 1}.json'


def ambiente(a, etapa, principal):
    import sklearn, scipy
    cpu = '?'
    if Path('/proc/cpuinfo').exists():
        cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '?')
    return dict(etapa=etapa, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, scipy=scipy.__version__, os=platform.platform(), cpu=cpu,
                logical_cpus=os.cpu_count(), workers=a.workers, thread_limit=1, budget_per_trajectory=BUDGET,
                seeds=RE.SEEDS, models=RE.MODELS, grade=GRADE, principal=a.principal)


def rodar(workers, func, jobs):
    t0 = time.perf_counter(); done = 0
    with Pool(workers, initializer=RE.init_worker) as pool:
        for fname, status, secs in pool.imap_unordered(func, jobs):
            done += 1
            print(f'[{done}/{len(jobs)}] {fname} {status} {secs:.0f}s (decorrido {(time.perf_counter()-t0)/60:.1f} min)', flush=True)


# ---------------------------------------------------------------- passo 1: ajuste
def unidades_ajuste(ok):
    us = []
    for s, f in rodadas():
        for m in RE.MODELS:
            for seed in ([None] if m in LINEARES else RE.SEEDS):
                if ok(s, f, m, seed):
                    us += [(s, f, m, seed, k) for k in range(len(GRADE[m]))]
    us.sort(key=lambda u: (CUSTO.get((u[0], u[2]), 3), u[0], u[1], u[2], -1 if u[3] is None else u[3], u[4]))
    return us


def avaliar(job):
    (s, f, m, seed, k), out = job
    dest = Path(out) / 'ajuste' / nome_ajuste(s, f, m, seed, k)
    if dest.exists():
        return dest.name, 'skip', 0.0
    from sklearn.metrics import matthews_corrcoef
    params = GRADE[m][k]
    random_state = RE.SEEDS[0] if seed is None else seed
    dev, _test, cols, folds, _ = RE.split(s, f)       # o teste não é usado
    warn_log, vals = [], []
    t0 = time.perf_counter()
    for tr, va in folds:
        pred, _ = RE.fit_predict(m, random_state, dev.iloc[tr][cols], dev.target.iloc[tr], dev.iloc[va][cols], warn_log, params)
        vals.append(float(matthews_corrcoef(dev.target.iloc[va], pred)))
    rec = dict(scenario=s, fold=f, model=m, seed=seed, random_state=random_state, order=k + 1, params=params,
               mcc_folds=vals, mcc=float(np.mean(vals)), seconds=time.perf_counter() - t0,
               n_warnings=len(warn_log), warnings=sorted(set(warn_log)))
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, dest)
    return dest.name, 'done', rec['seconds']


def ler_ajuste(out):
    """Grupos completos do ajuste, cada um com os registros na ordem da grade."""
    grupos = {}
    for f in sorted((out / 'ajuste').glob('*.json')):
        r = json.loads(f.read_text())
        grupos.setdefault((r['scenario'], r['fold'], r['model'], r['seed']), []).append(r)
    completos = {}
    for g, rs in grupos.items():
        rs.sort(key=lambda r: r['order'])
        if [r['order'] for r in rs] == list(range(1, len(GRADE[g[2]]) + 1)):
            assert [r['params'] for r in rs] == GRADE[g[2]], g
            completos[g] = rs
    return completos


def escolher(rs):
    """Maior MCC médio; empate (diferença de até 1e-12 para o maior) fica com a primeira na ordem da grade."""
    melhor = max(r['mcc'] for r in rs)
    return next(i for i, r in enumerate(rs) if r['mcc'] >= melhor - RE.EPS)


def escrever_choices(out, grupos):
    campos = ['scenario', 'fold', 'model', 'seed', 'order', 'params', 'C', 'min_samples_leaf', 'max_features',
              'mcc_val_1', 'mcc_val_2', 'mcc_val_3', 'mcc_mean', 'seconds', 'n_warnings', 'warnings', 'default', 'chosen']
    linhas = []
    for g in sorted(grupos, key=lambda g: (g[0], g[1], g[2], -1 if g[3] is None else g[3])):
        rs = grupos[g]; e = escolher(rs)
        for i, r in enumerate(rs):
            p = r['params']
            linhas.append(dict(scenario=r['scenario'], fold=r['fold'], model=r['model'],
                               seed='todas' if r['seed'] is None else r['seed'], order=r['order'],
                               params=json.dumps(p), C=p.get('C', ''), min_samples_leaf=p.get('min_samples_leaf', ''),
                               max_features=p.get('max_features', ''), mcc_val_1=repr(r['mcc_folds'][0]),
                               mcc_val_2=repr(r['mcc_folds'][1]), mcc_val_3=repr(r['mcc_folds'][2]),
                               mcc_mean=repr(r['mcc']), seconds=round(r['seconds'], 3), n_warnings=r['n_warnings'],
                               warnings=' | '.join(r['warnings']), default=p == RE.PARAMS_PADRAO[r['model']], chosen=i == e))
    with open(out / 'choices.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=campos); w.writeheader(); w.writerows(linhas)
    return linhas


def conferir_padrao(out, principal, grupos):
    """A configuração padrão tem de dar exatamente o MCC de validação (e o de cada divisão) da análise principal."""
    linhas, falhas = [], 0
    for (s, f, m, seed), rs in sorted(grupos.items(), key=lambda kv: str(kv[0])):
        d = next(r for r in rs if r['params'] == RE.PARAMS_PADRAO[m])
        for sd in (RE.SEEDS if seed is None else [seed]):
            t = principal / 'tasks' / f'{s}__{f}__{m}__{sd}.json'
            if not t.exists():
                linhas.append(dict(scenario=s, fold=f, model=m, seed=sd, status='AUSENTE')); falhas += 1; continue
            r = json.loads(t.read_text())
            folds = next(x['folds'] for x in r['trace'] if x['mask'] == '1' * r['n_available'])
            ok = d['mcc'] == r['validation_mcc_full'] and d['mcc_folds'] == folds
            falhas += not ok
            linhas.append(dict(scenario=s, fold=f, model=m, seed=sd, status='ok' if ok else 'FALHA',
                               mcc_ajuste=repr(d['mcc']), mcc_principal=repr(r['validation_mcc_full'])))
    pd.DataFrame(linhas).to_csv(out / 'check_padrao.csv', index=False)
    return len(linhas), falhas


def etapa_ajuste(a, out, principal, ok):
    (out / 'ajuste').mkdir(parents=True, exist_ok=True)
    (out / 'environment_ajuste.json').write_text(json.dumps(ambiente(a, 'ajuste', principal), indent=2))
    us = unidades_ajuste(ok)
    todo = [u for u in us if not (out / 'ajuste' / nome_ajuste(*u)).exists()]
    print(f'{len(us)} avaliações do ajuste; {len(us) - len(todo)} já feitas; {len(todo)} a fazer', flush=True)
    if todo:
        rodar(a.workers, avaliar, [(u, str(out)) for u in todo])
    grupos = ler_ajuste(out)
    linhas = escrever_choices(out, grupos)
    n_lin = sum(l['model'] in LINEARES for l in linhas)
    print(f'choices.csv: {len(linhas)} linhas ({n_lin} de 110 dos lineares; {len(linhas) - n_lin} de 220 da floresta)')
    n, falhas = conferir_padrao(out, principal, grupos)
    print(f'check_padrao.csv: {n} comparações com a análise principal; {falhas} com falha')
    if falhas:
        sys.exit(1)


# ---------------------------------------------------------------- projeção
def tarefas(out, ok):
    return RE.all_tasks(out, BUDGET, lambda t: ok(t[0], t[1], t[2], t[3]))


def etapa_projecao(a, out, principal, ok):
    grupos = ler_ajuste(out)
    linhas = []
    for t in tarefas(out, ok):
        s, f, m, seed = t[:4]
        g = chave(s, f, m, seed)
        if g not in grupos:
            sys.exit(f'falta o ajuste de {g}: rode a etapa ajuste')
        r = grupos[g][escolher(grupos[g])]
        linhas.append(dict(scenario=s, fold=f, model=m, seed=seed, params=r['params'], seconds_per_evaluation=r['seconds'],
                           projected_seconds=AVALIACOES_POR_BUSCA * r['seconds']))
    if not linhas:
        sys.exit('nenhuma tarefa selecionada')
    total = sum(l['projected_seconds'] for l in linhas)
    maior = max(l['projected_seconds'] for l in linhas)
    relogio = total / a.workers + maior          # limite simples: soma dividida por N, mais a maior tarefa
    agora = datetime.now()
    fim = agora + timedelta(seconds=relogio)
    variante = 'completa' if fim <= PRAZO else 'reduzida'
    por_modelo = {m: sum(l['projected_seconds'] for l in linhas if l['model'] == m) / 3600 for m in RE.MODELS}
    res = dict(data=agora.isoformat(timespec='seconds'), workers=a.workers, tarefas=len(linhas),
               regra='cada busca com 300 avaliações vezes o tempo medido no ajuste para a configuração escolhida; '
                     'relógio = soma / workers + maior tarefa; variante completa se o fim previsto não passar do prazo',
               horas_cpu_por_modelo=por_modelo, horas_cpu_total=total / 3600, maior_tarefa_horas=maior / 3600,
               horas_relogio=relogio / 3600, fim_previsto=fim.isoformat(timespec='minutes'),
               prazo=PRAZO.isoformat(timespec='minutes'), variante=variante, por_tarefa=linhas)
    (out / 'projecao.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != 'por_tarefa'}, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- passo 2: busca
def etapa_busca(a, out, principal, ok):
    proj = out / 'projecao.json'
    if not proj.exists():
        sys.exit('rode antes a etapa projecao')
    if json.loads(proj.read_text())['variante'] != 'completa':
        sys.exit('a projeção indica a variante reduzida da floresta, que este script não implementa: '
                 'pare e combine com o autor antes de seguir')
    cp = out / 'check_padrao.csv'
    if not cp.exists() or (pd.read_csv(cp).status != 'ok').any():
        sys.exit('check_padrao.csv ausente ou com falha: a configuração padrão não reproduz a análise principal')
    grupos = ler_ajuste(out)
    jobs = []
    for t in tarefas(out, ok):
        s, f, m, seed = t[:4]; nome = f'{s}__{f}__{m}__{seed}'
        g = chave(s, f, m, seed)
        if g not in grupos:
            sys.exit(f'falta o ajuste de {g}: rode a etapa ajuste')
        params = grupos[g][escolher(grupos[g])]['params']
        reg, tarefa, cache = out / 'params' / f'{nome}.json', out / 'tasks' / f'{nome}.json', out / 'eval_cache' / f'{nome}.jsonl'
        if tarefa.exists() and json.loads(tarefa.read_text()).get('params') != params:
            sys.exit(f'{nome}: a tarefa gravada usou {json.loads(tarefa.read_text()).get("params")}, mas a escolha é {params}')
        if reg.exists() and json.loads(reg.read_text()) != params:
            sys.exit(f'{nome}: os parâmetros gravados são {json.loads(reg.read_text())}, mas a escolha é {params}')
        if cache.exists() and not reg.exists():
            sys.exit(f'{nome}: há cache sem parâmetros gravados')
        jobs.append((t + (params,), reg, tarefa, cache))
    # Só depois de conferir todas as tarefas: grava os parâmetros e copia os caches reaproveitáveis.
    (out / 'params').mkdir(parents=True, exist_ok=True); (out / 'eval_cache').mkdir(parents=True, exist_ok=True)
    (out / 'tasks').mkdir(parents=True, exist_ok=True)
    log = out / 'cache_reaproveitado.csv'
    for job, reg, tarefa, cache in jobs:
        params = job[6]
        if not reg.exists():
            tmp = reg.with_suffix('.tmp'); tmp.write_text(json.dumps(params)); os.replace(tmp, reg)
        if params == RE.PARAMS_PADRAO[job[2]] and not cache.exists() and not tarefa.exists():
            origem = principal / 'eval_cache' / cache.name
            if not origem.exists():
                sys.exit(f'falta o cache da análise principal: {origem}')
            # Anota antes de copiar: se a cópia for interrompida, a retomada copia de novo e anota outra linha igual.
            linhas = sum(1 for l in origem.read_text().splitlines() if l.strip())
            novo = not log.exists()
            with open(log, 'a', newline='') as fh:
                w = csv.writer(fh)
                if novo:
                    w.writerow(['task', 'params', 'origem', 'linhas', 'data'])
                w.writerow([cache.stem, json.dumps(params), str(Path(a.principal) / 'eval_cache' / cache.name), linhas, datetime.now().isoformat(timespec='seconds')])
            tmp = cache.with_suffix('.tmp'); shutil.copyfile(origem, tmp); os.replace(tmp, cache)
    (out / 'environment.json').write_text(json.dumps(ambiente(a, 'busca', principal), indent=2))
    todo = [j[0] for j in jobs if not j[2].exists()]
    print(f'{len(jobs)} tarefas; {len(jobs) - len(todo)} já concluídas; {len(todo)} a executar', flush=True)
    if todo:
        rodar(a.workers, RE.run_task, todo)


# ---------------------------------------------------------------- conferência
def sem_tempos(o):
    if isinstance(o, dict):
        return {k: sem_tempos(v) for k, v in o.items() if not k.endswith('seconds')}
    if isinstance(o, list):
        return [sem_tempos(x) for x in o]
    return o


def etapa_conferencia(a, out, principal):
    (out / 'tasks').mkdir(parents=True, exist_ok=True)
    (out / 'environment.json').write_text(json.dumps(ambiente(a, 'conferencia', principal), indent=2))
    seed = RE.SEEDS[0]
    jobs = [(s, f, m, seed, str(out), BUDGET, dict(RE.PARAMS_PADRAO[m])) for s, f, m in CONFERENCIA]
    todo = [j for j in jobs if not (out / 'tasks' / f'{j[0]}__{j[1]}__{j[2]}__{j[3]}.json').exists()]
    print(f'{len(jobs)} tarefas; {len(jobs) - len(todo)} já concluídas; {len(todo)} a executar', flush=True)
    if todo:
        rodar(a.workers, RE.run_task, todo)
    linhas, falhas, maior = [], 0, 0.0
    for s, f, m, sd, *_ in jobs:
        nome = f'{s}__{f}__{m}__{sd}'
        ja = json.loads((principal / 'tasks' / f'{nome}.json').read_text())
        jb = json.loads((out / 'tasks' / f'{nome}.json').read_text())
        assert jb.pop('params') == RE.PARAMS_PADRAO[m]
        ja, jb = sem_tempos(ja), sem_tempos(jb)
        campos = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
        dif = 0.0
        with np.load(principal / 'predictions' / f'{nome}.npz') as xa, np.load(out / 'predictions' / f'{nome}.npz') as xb:
            if set(xa.files) != set(xb.files):
                campos.append('predictions (campos)')
            for k in sorted(set(xa.files) & set(xb.files)):
                if k.endswith('_score'):
                    d = float(np.max(np.abs(xa[k] - xb[k]))) if xa[k].shape == xb[k].shape else float('inf')
                    dif = max(dif, d)
                    if not d <= 1e-9:
                        campos.append(k)
                elif not np.array_equal(xa[k], xb[k]):
                    campos.append(k)
        maior = max(maior, dif); falhas += bool(campos)
        linhas.append(f'{nome}: ' + ('igual (exceto tempos e params)' if not campos else 'difere em ' + ', '.join(campos))
                      + f'; maior diferença nos escores: {dif:.3g}')
    linhas.append(f'{len(jobs)} tarefas comparadas; {falhas} reprovadas; maior diferença nos escores: {maior:.3g}')
    (out / 'compare.txt').write_text('\n'.join(linhas) + '\n')
    print('\n'.join(linhas))
    if falhas:
        sys.exit(1)


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description='Análise (h): busca em grade dos hiperparâmetros')
    ap.add_argument('etapa', choices=['ajuste', 'projecao', 'busca', 'conferencia'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--principal', required=True, help='pasta da análise principal com as mesmas sementes')
    ap.add_argument('--workers', type=int, required=True)
    ap.add_argument('--scenario', choices=['classes', 'commits'])
    ap.add_argument('--fold')
    ap.add_argument('--model', choices=RE.MODELS)
    ap.add_argument('--seed', type=int)
    a = ap.parse_args()
    out, principal = Path(a.out).resolve(), Path(a.principal).resolve()
    proibida = (RE.ROOT / 'results').resolve()
    if out == proibida or proibida in out.parents:
        sys.exit('a saída não pode ficar em results/')
    env = principal / 'environment.json'
    if not env.exists() or json.loads(env.read_text()).get('seeds') != RE.SEEDS:
        sys.exit(f'{principal} não tem environment.json com as sementes {RE.SEEDS}')
    out.mkdir(parents=True, exist_ok=True)
    ok = lambda s, f, m, seed: ((a.scenario is None or s == a.scenario) and (a.fold is None or f == a.fold)
                                and (a.model is None or m == a.model) and (a.seed is None or seed in (None, a.seed)))
    if a.etapa == 'ajuste':
        etapa_ajuste(a, out, principal, ok)
    elif a.etapa == 'projecao':
        etapa_projecao(a, out, principal, ok)
    elif a.etapa == 'busca':
        etapa_busca(a, out, principal, ok)
    else:
        etapa_conferencia(a, out, principal)


if __name__ == '__main__':
    main()
