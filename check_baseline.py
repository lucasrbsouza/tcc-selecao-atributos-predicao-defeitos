"""Confere a linha de base (todos os atributos) da versão final contra a da versão defendida.

A regressão logística (lbfgs) e a SVM linear (dual=False) são determinísticas: com todos os atributos, o ajuste não
depende da semente. Por isso, para cada cenário e rodada, a tarefa da semente 101 da versão defendida tem de coincidir
com a de cada semente da versão final (seeds_final.json):
  - iguais: validation_mcc_full; em full, mcc, f1, auc, tn, fp, fn e tp; e o vetor full_pred das previsões;
  - full_score: diferença absoluta de até 1e-9 (a maior diferença é informada).
São 22 combinações (11 rodadas × 2 classificadores) × 5 sementes = 110 comparações. Termina com código 1 se alguma
comparação falhar ou se faltar tarefa.

Uso: python check_baseline.py results results_final
"""
import json
import sys
from pathlib import Path

import numpy as np

import run_experiment as RE

SEMENTE_REF = 101
TOL_SCORE = 1e-9
CAMPOS_FULL = ['mcc', 'f1', 'auc', 'tn', 'fp', 'fn', 'tp']
MODELOS = ['LR', 'SVM']


def carregar(pasta, nome):
    """JSON da tarefa e (full_pred, full_score) das previsões, ou None se faltar algum dos dois arquivos."""
    tarefa, prev = pasta / 'tasks' / f'{nome}.json', pasta / 'predictions' / f'{nome}.npz'
    if not (tarefa.exists() and prev.exists()):
        return None
    with np.load(prev) as z:
        return json.loads(tarefa.read_text()), z['full_pred'], z['full_score']


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    defendida, final = Path(sys.argv[1]), Path(sys.argv[2])
    sementes = RE.seeds_final()
    rodadas = [('classes', p) for p in RE.VERSIONS] + [('commits', 'temporal')]
    esperadas = len(rodadas) * len(MODELOS) * len(sementes)
    conferidas = falhas = ausentes = 0
    maior, onde = 0.0, '-'
    for cenario, rodada in rodadas:
        for modelo in MODELOS:
            ref_nome = f'{cenario}__{rodada}__{modelo}__{SEMENTE_REF}'
            ref = carregar(defendida, ref_nome)
            for semente in sementes:
                nome = f'{cenario}__{rodada}__{modelo}__{semente}'
                novo = carregar(final, nome)
                if ref is None or novo is None:
                    ausentes += 1
                    print(f'{nome}: AUSENTE ({ref_nome if ref is None else nome})')
                    continue
                (jr, pr, sr), (jn, pn, sn) = ref, novo
                problemas = []
                if jn['validation_mcc_full'] != jr['validation_mcc_full']:
                    problemas.append('validation_mcc_full')
                problemas += [f'full.{k}' for k in CAMPOS_FULL if jn['full'][k] != jr['full'][k]]
                if not np.array_equal(pn, pr):
                    problemas.append('full_pred')
                if sn.shape != sr.shape:
                    problemas.append('full_score (tamanho)')
                else:
                    d = float(np.max(np.abs(sn - sr))) if sn.size else 0.0
                    if not d <= TOL_SCORE:          # também falha se d for NaN
                        problemas.append(f'full_score ({d:.3g})')
                    if d > maior or d != d:
                        maior, onde = d, nome
                    if not problemas:
                        print(f'{nome}: ok (maior diferença em full_score {d:.3g})')
                conferidas += 1
                if problemas:
                    falhas += 1
                    print(f'{nome}: FALHA em ' + ', '.join(problemas))
    print(f'{esperadas} comparações esperadas; {conferidas} feitas; {falhas} com falha; {ausentes} ausentes')
    print(f'maior diferença em full_score: {maior:.3g} ({onde})')
    sys.exit(1 if (falhas or ausentes or conferidas != esperadas) else 0)


if __name__ == '__main__':
    main()
