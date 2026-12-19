"""Análise (h): busca em grade dos hiperparâmetros (REGISTRO_VERSAO_FINAL.md, "O que será reportado").

Lê <tuning>/choices.csv e <tuning>/tasks/ (modelos ajustados) e <results>/tasks/ (análise principal, modelos com os
hiperparâmetros padrão). Regras de analyze.py e analyze_nohadoop.py: a unidade é o projeto de teste nas classes e a
família nos commits; as sementes são agregadas pela média dentro de cada unidade; teste de Wilcoxon pareado
unilateral para ganho (zero_method='wilcox'), com correção de Holm sobre os três classificadores de cada cenário;
correlação bisserial de postos pareada; Hodges-Lehmann com intervalo de confiança exato de 95%. As funções
estatísticas são cópias das de analyze_nohadoop.py, que executa ao ser importado.

Uso: python analyze_tuning.py results_final results_final/tuning
Saídas em <tuning>/analysis/:
  1. choices_summary.csv, choices_by_round.csv: configurações escolhidas, por cenário e classificador;
  2. baseline_effect_by_unit.csv, baseline_effect.csv: MCC no teste do modelo ajustado menos o do padrão,
     com todos os atributos, por unidade;
  3. differences_by_seed.csv, differences_by_unit.csv, tests.csv: ΔMCC da seleção com os modelos ajustados;
  4. ΔF1 e ΔAUC em differences_by_unit.csv e tests.csv; reduction.csv: número de atributos e redução;
  5. validation_vs_test_raw.csv, validation_vs_test.csv: ganho na validação interna e ganho no teste;
  e warnings.csv: avisos no ajuste e na busca.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata

ROOT = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results_final'
TUN = Path(sys.argv[2]) if len(sys.argv) > 2 else RES / 'tuning'
OUT = TUN / 'analysis'
OUT.mkdir(parents=True, exist_ok=True)
METRICS = ['mcc', 'f1', 'auc', 'precision', 'recall']
MODELS = ['LR', 'RF', 'SVM']
SCEN = ['classes', 'commits']
LINEARES = ('LR', 'SVM')
EPS = 1e-12


def tasks(d):
    return {f.name: json.loads(f.read_text()) for f in sorted((d / 'tasks').glob('*.json'))}


def rank_biserial(d):
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d)); wp = r[d > 0].sum(); wm = r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def signed_rank_cdf(n):
    counts = np.zeros(n * (n + 1) // 2 + 1); counts[0] = 1.0
    for r in range(1, n + 1):
        shifted = np.zeros_like(counts); shifted[r:] = counts[:-r]; counts = counts + shifted
    return np.cumsum(counts / counts.sum())


def hodges_lehmann(v, conf=0.95):
    v = np.asarray(v, float); n = len(v)
    i, j = np.triu_indices(n); walsh = np.sort((v[i] + v[j]) / 2)
    cdf = signed_rank_cdf(n)
    k = int(np.searchsorted(cdf, (1 - conf) / 2, side='right')) - 1
    if k < 0:
        return float(np.median(walsh)), float(walsh[0]), float(walsh[-1]), 1.0
    return float(np.median(walsh)), float(walsh[k]), float(walsh[len(walsh) - 1 - k]), float(1 - 2 * cdf[k])


def unit_rows(rs, treatments=('full', 'hc')):
    rows = []
    for r in rs.values():
        base = dict(scenario=r['scenario'], model=r['model'], seed=r['seed'])
        for t in treatments:
            if r['scenario'] == 'classes':
                rows.append(dict(**base, unit=r['fold'], treatment=t, **{k: r[t][k] for k in METRICS}))
            else:
                for u, mu in r[t]['by_group']['family'].items():
                    rows.append(dict(**base, unit=u, treatment=t, **{k: mu[k] for k in METRICS}))
    return pd.DataFrame(rows)


def describe(d):
    d = np.asarray(d, float); q1, q3 = np.percentile(d, [25, 75])
    return dict(n_units=len(d), n_positive=int((d > EPS).sum()), n_negative=int((d < -EPS).sum()),
                n_zero=int((np.abs(d) <= EPS).sum()), median=float(np.median(d)), mean=float(d.mean()),
                q1=float(q1), q3=float(q3), iqr=float(q3 - q1))


# ---------------------------------------------------------------- leitura e conferência
ch = pd.read_csv(TUN / 'choices.csv', dtype={'seed': str}, float_precision='round_trip')
assert len(ch) == 330 and ch.model.isin(LINEARES).sum() == 110, 'choices.csv incompleto'
assert (ch.groupby(['scenario', 'fold', 'model', 'seed']).chosen.sum() == 1).all()
new = tasks(TUN)
assert len(new) == 165, f'{len(new)} tarefas em {TUN / "tasks"}; esperadas 165'
old = tasks(RES)
assert set(new) <= set(old), 'faltam tarefas da análise principal'
escolha = {(r.scenario, r.fold, r.model, r.seed): (json.loads(r.params), r.mcc_mean) for r in ch[ch.chosen].itertuples()}
for r in new.values():
    k = (r['scenario'], r['fold'], r['model'], 'todas' if r['model'] in LINEARES else str(r['seed']))
    assert r['params'] == escolha[k][0], f'tarefa {k} com parâmetros diferentes da escolha'
    # a busca começa pelo conjunto completo, com a mesma avaliação do ajuste
    assert r['validation_mcc_full'] == escolha[k][1], f'tarefa {k}: MCC de validação diferente do ajuste'
old = {k: old[k] for k in new}

# ---------------------------------------------------------------- 1. configurações escolhidas
chosen = ch[ch.chosen].copy()
n_grupos = chosen.groupby(['scenario', 'model']).size().rename('groups')
s1 = chosen.groupby(['scenario', 'model', 'order', 'params']).size().rename('times_chosen').reset_index()
s1 = s1.merge(n_grupos.reset_index(), on=['scenario', 'model'])
s1['share'] = s1.times_chosen / s1.groups
s1['default'] = s1.apply(lambda r: r.params == ch[(ch.model == r.model) & ch.default].params.iloc[0], axis=1)
s1.to_csv(OUT / 'choices_summary.csv', index=False)
dflt = ch[ch.default][['scenario', 'fold', 'model', 'seed', 'mcc_mean']].rename(columns={'mcc_mean': 'mcc_default'})
byr = chosen[['scenario', 'fold', 'model', 'seed', 'order', 'params', 'mcc_mean', 'n_warnings', 'default']].merge(
    dflt, on=['scenario', 'fold', 'model', 'seed'])
byr['validation_gain_over_default'] = byr.mcc_mean - byr.mcc_default
byr.to_csv(OUT / 'choices_by_round.csv', index=False)

# ---------------------------------------------------------------- 2. efeito do ajuste na linha de base
a = unit_rows(new, ('full',)).rename(columns={'mcc': 'mcc_tuned'})[['scenario', 'model', 'unit', 'seed', 'mcc_tuned']]
b = unit_rows(old, ('full',)).rename(columns={'mcc': 'mcc_default'})[['scenario', 'model', 'unit', 'seed', 'mcc_default']]
base = a.merge(b, on=['scenario', 'model', 'unit', 'seed'], validate='one_to_one')
assert len(base) == len(a) == len(b)
base['d_mcc'] = base.mcc_tuned - base.mcc_default
bu = base.groupby(['scenario', 'model', 'unit'])[['mcc_tuned', 'mcc_default', 'd_mcc']].mean().reset_index()
bu.to_csv(OUT / 'baseline_effect_by_unit.csv', index=False)
pd.DataFrame([dict(scenario=s, model=m, **describe(bu[(bu.scenario == s) & (bu.model == m)].d_mcc))
              for s in SCEN for m in MODELS]).to_csv(OUT / 'baseline_effect.csv', index=False)

# ---------------------------------------------------------------- 3 e 4. ΔMCC, ΔF1 e ΔAUC da seleção
u = unit_rows(new)
w = u.pivot_table(index=['scenario', 'model', 'unit', 'seed'], columns='treatment', values=METRICS).reset_index()
w.columns = ['_'.join(c).strip('_') for c in w.columns]
for m in METRICS:
    w[f'd_{m}'] = w[f'{m}_hc'] - w[f'{m}_full']
w.to_csv(OUT / 'differences_by_seed.csv', index=False)
cols = [f'{m}_full' for m in METRICS] + [f'{m}_hc' for m in METRICS] + [f'd_{m}' for m in METRICS]
pu = w.groupby(['scenario', 'model', 'unit'])[cols].mean().reset_index()
pu.to_csv(OUT / 'differences_by_unit.csv', index=False)
rows = []
for s in SCEN:
    part = []
    for mo in MODELS:
        g = pu[(pu.scenario == s) & (pu.model == mo)]; d = g.d_mcc.to_numpy()
        nz = d[np.abs(d) > EPS]
        if len(nz) == 0:
            W, p = np.nan, 1.0
        else:
            res = wilcoxon(d, alternative='greater', zero_method='wilcox'); W, p = float(res.statistic), float(res.pvalue)
        hl, lo, hi, cf = hodges_lehmann(d)
        part.append(dict(scenario=s, model=mo, **describe(d), W=W, p_greater=p, rank_biserial=rank_biserial(d),
                         hodges_lehmann=hl, ci_low=lo, ci_high=hi, ci_conf=cf,
                         median_df1=float(g.d_f1.median()), median_dauc=float(g.d_auc.median())))
    t = pd.DataFrame(part); t['p_holm'] = holm(t.p_greater.to_numpy()); t['reject_H0_5pct'] = t.p_holm < 0.05
    rows.append(t)
tests = pd.concat(rows, ignore_index=True)
tests.to_csv(OUT / 'tests.csv', index=False)

sel = pd.DataFrame([dict(scenario=r['scenario'], fold=r['fold'], model=r['model'], seed=r['seed'],
                         params=json.dumps(r['params']), n_available=r['n_available'], n_selected=len(r['selected']),
                         selected=' '.join(r['selected']), validation_mcc_full=r['validation_mcc_full'],
                         validation_mcc_selected=r['validation_mcc_selected'],
                         validation_gain=r['validation_mcc_selected'] - r['validation_mcc_full'],
                         test_mcc_full=r['full']['mcc'], test_mcc_hc=r['hc']['mcc'], test_gain=r['hc']['mcc'] - r['full']['mcc'],
                         unique_evaluations=r['unique_evaluations'], search_seconds=r['search_seconds'],
                         n_warnings=r['n_warnings'], stops=','.join(t['stop'] for t in r['trajectories']))
                    for r in new.values()])
sel['reduction'] = 1 - sel.n_selected / sel.n_available
sel.groupby(['scenario', 'model']).agg(
    n_available=('n_available', 'first'), selected_mean=('n_selected', 'mean'), selected_median=('n_selected', 'median'),
    selected_min=('n_selected', 'min'), selected_max=('n_selected', 'max'), reduction_mean=('reduction', 'mean'),
    reduction_median=('reduction', 'median')).round(4).to_csv(OUT / 'reduction.csv')

# ---------------------------------------------------------------- 5. ganho na validação e no teste
sel.to_csv(OUT / 'validation_vs_test_raw.csv', index=False)
sel.groupby(['scenario', 'model']).agg(
    searches=('seed', 'size'), validation_gain_mean=('validation_gain', 'mean'),
    validation_gain_median=('validation_gain', 'median'), test_gain_mean=('test_gain', 'mean'),
    test_gain_median=('test_gain', 'median'), evaluations_mean=('unique_evaluations', 'mean'),
    stopped_by_budget=('stops', lambda x: int(sum(s.count('budget') for s in x))),
    search_hours=('search_seconds', lambda x: x.sum() / 3600),
    warnings=('n_warnings', 'sum')).to_csv(OUT / 'validation_vs_test.csv')

# ---------------------------------------------------------------- avisos
wr = []
for (mo, p), g in ch.groupby(['model', 'params']):
    msgs = sorted({x for v in g.warnings.dropna() for x in str(v).split(' | ') if x})
    wr.append(dict(source='ajuste', model=mo, params=p, evaluations=len(g), with_warnings=int((g.n_warnings > 0).sum()),
                   warnings=int(g.n_warnings.sum()), messages=' | '.join(msgs)))
for (s, mo), g in sel.groupby(['scenario', 'model']):
    msgs = sorted({x for r in new.values() if r['scenario'] == s and r['model'] == mo for x in r['warnings']})
    wr.append(dict(source=f'busca {s}', model=mo, params='', evaluations=len(g), with_warnings=int((g.n_warnings > 0).sum()),
                   warnings=int(g.n_warnings.sum()), messages=' | '.join(msgs)))
pd.DataFrame(wr).to_csv(OUT / 'warnings.csv', index=False)

pd.set_option('display.width', 200)
print(s1.to_string(index=False))
print(pd.read_csv(OUT / 'baseline_effect.csv').round(4).to_string(index=False))
print(tests[['scenario', 'model', 'n_units', 'n_positive', 'n_negative', 'median', 'q1', 'q3', 'p_greater', 'p_holm',
             'rank_biserial', 'hodges_lehmann', 'ci_low', 'ci_high', 'median_df1', 'median_dauc']].round(4).to_string(index=False))
print(pd.read_csv(OUT / 'validation_vs_test.csv').round(4).to_string(index=False))
print(pd.DataFrame(wr)[['source', 'model', 'params', 'evaluations', 'with_warnings', 'warnings']].to_string(index=False))
