"""Contagem de commits com `fix` verdadeiro por identificador e por período (nenhum modelo é treinado).

Usa data/commits/apachejit_total.csv, com os mesmos períodos de run_experiment.py:
  - desenvolvimento: year <= 2016;
  - teste: year >= 2017 (2017 a 2019; o mesmo conjunto de apachejit_test_large.csv).
O identificador é a coluna `project` (por exemplo, apache/hadoop); a família segue FAMILY de run_experiment.py.
Para cada identificador e período: número de commits, de commits com `fix` verdadeiro e de commits com `buggy`
verdadeiro (rótulo usado no experimento). As linhas "(total)" somam todos os identificadores.

Uso: python count_fix.py [results_final] [data]
Saída: <results>/analysis/fix_by_identifier_period.csv
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results_final'
DATA = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'data'
A = RES / 'analysis'; A.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from run_experiment import FAMILY

j = pd.read_csv(DATA / 'commits' / 'apachejit_total.csv', usecols=['commit_id', 'project', 'year', 'fix', 'buggy'])
assert len(j) == 106674 and j.buggy.sum() == 28239
assert j.fix.dtype == bool and j.buggy.dtype == bool
pub = pd.read_csv(DATA / 'commits' / 'apachejit_test_large.csv', usecols=['commit_id'])
assert set(j[j.year >= 2017].commit_id) == set(pub.commit_id)

j['period'] = j.year.map(lambda y: 'desenvolvimento' if y <= 2016 else 'teste')
j['family'] = j.project.map(FAMILY).fillna(j.project.str.replace('apache/', '', regex=False))


def conta(g):
    return pd.Series(dict(year_min=g.year.min(), year_max=g.year.max(), commits=len(g),
                          fix_true=int(g.fix.sum()), buggy_true=int(g.buggy.sum())))


t = j.groupby(['project', 'family', 'period']).apply(conta, include_groups=False).reset_index()
tot = j.groupby('period').apply(conta, include_groups=False).reset_index()
tot['project'] = '(total)'; tot['family'] = '(total)'
t = pd.concat([t, tot], ignore_index=True)

# Identificadores sem commits num período aparecem com zero, para que a ausência fique explícita.
idx = pd.MultiIndex.from_product([sorted(j.project.unique()), ['desenvolvimento', 'teste']], names=['project', 'period'])
miss = idx.difference(pd.MultiIndex.from_frame(t[['project', 'period']]))
if len(miss):
    z = pd.DataFrame(list(miss), columns=['project', 'period'])
    z['family'] = z.project.map(FAMILY).fillna(z.project.str.replace('apache/', '', regex=False))
    z[['commits', 'fix_true', 'buggy_true']] = 0
    t = pd.concat([t, z], ignore_index=True)

t['fix_pct'] = (100 * t.fix_true / t.commits.where(t.commits > 0)).round(2)
t['buggy_pct'] = (100 * t.buggy_true / t.commits.where(t.commits > 0)).round(2)
t['_ord'] = (t.project == '(total)').astype(int)
t = t.sort_values(['_ord', 'project', 'period']).drop(columns='_ord')
cols = ['project', 'family', 'period', 'year_min', 'year_max', 'commits', 'fix_true', 'fix_pct', 'buggy_true', 'buggy_pct']
t = t[cols]
for c in ['year_min', 'year_max', 'commits', 'fix_true', 'buggy_true']:
    t[c] = t[c].astype('Int64')

for p in ['desenvolvimento', 'teste']:
    s = t[(t.project != '(total)') & (t.period == p)]
    r = t[(t.project == '(total)') & (t.period == p)].iloc[0]
    assert s.commits.sum() == r.commits and s.fix_true.sum() == r.fix_true and s.buggy_true.sum() == r.buggy_true

t.to_csv(A / 'fix_by_identifier_period.csv', index=False)
pd.set_option('display.width', 200)
print(t.to_string(index=False))
print('Saída:', A / 'fix_by_identifier_period.csv')
