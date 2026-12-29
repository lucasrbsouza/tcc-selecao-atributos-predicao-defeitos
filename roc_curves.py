"""Curvas ROC a partir dos escores gravados em predictions/ (nenhum modelo é reajustado).

Para cada cenário, classificador e tratamento (todos os atributos e seleção), cada tarefa dá uma curva ROC
no seu teste externo: nas classes, o projeto deixado de fora; nos commits, o teste de 2017 a 2019. A curva da
figura é a média vertical dessas curvas: a sensibilidade média em cada valor de uma grade de 201 pontos da
taxa de falsos positivos (50 tarefas nas classes, 10 projetos × 5 sementes; 5 nos commits). A AUC informada
é a média das AUC das tarefas, a mesma de tasks/, e não a área da curva média.

Conferências:
  - a AUC recalculada a partir de predictions/ coincide com a gravada em tasks/ (diferença até 1e-12);
  - se os dados estiverem em data/, o vetor y gravado coincide com o rótulo dos dados, na mesma ordem.

Ponto de operação: a taxa de falsos positivos e a sensibilidade no limiar fixo (probabilidade maior que 0,5 na
regressão logística e na floresta; escore maior que 0 na SVM), calculadas a partir da matriz de confusão de cada
tarefa e promediadas entre as tarefas, como as curvas. É o ponto das métricas das tabelas (MCC, precisão e
sensibilidade); a curva mostra os demais limiares possíveis. Na figura principal, os pontos aparecem só nos commits:
nas classes, a média dos pontos de projetos com prevalências muito diferentes não cai sobre a curva média, e os
pontos são mostrados por projeto nas figuras do apêndice.

Mesmo número de falsos positivos (commits): o modelo com todos os atributos no limiar que dá o mesmo número de falsos
positivos que a seleção tem no limiar fixo, com o MCC e a sensibilidade nesse limiar, em média nas cinco sementes.
É um diagnóstico descritivo no teste: separa o ganho de MCC da seleção na parte que viria só da mudança do ponto de
operação e na diferença de ordenação entre os dois modelos nesse ponto. Na floresta, os escores em degraus
(frações das 100 árvores) têm empates, e o número de falsos positivos obtido (fp_full_matched) pode ficar abaixo
do da seleção.

Apêndice (classes): uma figura por classificador, com um painel por projeto de teste; em cada painel, a curva é a
média vertical das cinco sementes, e a AUC informada é a média das AUC das cinco tarefas.

Uso: python roc_curves.py [results_final] [data]
Saída: <results>/analysis/roc_curves.csv, roc_auc_check.csv, roc_operating_points.csv, roc_full_at_selection_fp.csv,
roc_curves_classes_by_project.csv;
<results>/figures/fig_roc.png e fig_roc_classes_LR.png, fig_roc_classes_RF.png, fig_roc_classes_SVM.png
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.lines
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results_final'
DATA = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'data'
A = RES / 'analysis'; A.mkdir(parents=True, exist_ok=True)
FIG = RES / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from run_experiment import VERSIONS

MODELS = ['LR', 'RF', 'SVM']; SCEN = ['classes', 'commits']; TREAT = ['full', 'hc']
GRID = np.linspace(0, 1, 201)
TOL = 1e-12

# Estilo de figures.py
LABEL = {'LR': 'Regressão logística', 'RF': 'Floresta aleatória', 'SVM': 'SVM linear'}
COLOR = {'LR': '#2a78d6', 'RF': '#eb6834', 'SVM': '#1baf7a'}
INK, INK2, GRIDC = '#0b0b0b', '#52514e', '#e4e3df'
SCEN_LABEL = {'classes': 'Classes (10 projetos)', 'commits': 'Commits (teste 2017–2019)'}
TREAT_LABEL = {'full': 'Todos os atributos', 'hc': 'Seleção'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False})


def rotulos_dos_dados():
    """Rótulos do teste de cada tarefa, na ordem de run_experiment.py; None se data/ não existir."""
    csv = DATA / 'commits' / 'apachejit_total.csv'
    if not csv.exists():
        return None
    ref = {}
    for project, version in VERSIONS.items():
        d = pd.read_csv(DATA / 'classes' / f'{project}-{version}.csv')
        ref[('classes', project)] = (d.bug > 0).astype(int).to_numpy()
    j = pd.read_csv(csv, usecols=['year', 'buggy'])
    ref[('commits', 'temporal')] = j[j.year >= 2017].buggy.astype(int).to_numpy()
    return ref


ref = rotulos_dos_dados()
tasks = [json.loads(p.read_text()) for p in sorted((RES / 'tasks').glob('*.json'))]
assert len(tasks) == 165, f'esperadas 165 tarefas, encontradas {len(tasks)}'

check, curves, ops, proj = [], {}, [], {}
for r in tasks:
    s, fold, m, seed = r['scenario'], r['fold'], r['model'], r['seed']
    z = np.load(RES / 'predictions' / f'{s}__{fold}__{m}__{seed}.npz')
    y = z['y']
    if ref is not None:
        assert np.array_equal(y, ref[(s, fold)]), f'y difere dos dados: {s}/{fold}/{m}/{seed}'
    for t in TREAT:
        score = z[f'{t}_score']
        assert len(score) == len(y) == r[t]['n']
        auc = roc_auc_score(y, score)
        diff = abs(auc - r[t]['auc'])
        assert diff <= TOL, f'AUC difere de tasks/: {s}/{fold}/{m}/{seed}/{t} ({diff})'
        check.append(dict(scenario=s, fold=fold, model=m, seed=seed, treatment=t,
                          auc_tasks=r[t]['auc'], auc_predictions=auc, diff=diff))
        fpr, tpr, _ = roc_curve(y, score)
        tpr_grid = np.interp(GRID, fpr, tpr)
        tpr_grid[0] = 0.0
        curves.setdefault((s, m, t), []).append(tpr_grid)
        # ponto de operação no limiar fixo, a partir da matriz de confusão gravada em tasks/
        c = r[t]
        pred = z[f'{t}_pred']
        assert int(((pred == 1) & (y == 0)).sum()) == c['fp'] and int(((pred == 1) & (y == 1)).sum()) == c['tp']
        ops.append(dict(scenario=s, fold=fold, model=m, seed=seed, treatment=t, fpr=c['fp'] / (c['fp'] + c['tn']),
                        tpr=c['tp'] / (c['tp'] + c['fn']), fp=c['fp'], tp=c['tp'], tn=c['tn'], fn=c['fn']))
        if s == 'classes':
            proj.setdefault((fold, m, t), []).append((tpr_grid, r[t]['auc']))

check = pd.DataFrame(check)
check.to_csv(A / 'roc_auc_check.csv', index=False)

rows = []
for (s, m, t), lst in curves.items():
    mat = np.vstack(lst)
    auc = check[(check.scenario == s) & (check.model == m) & (check.treatment == t)].auc_tasks
    for x, mean, sd in zip(GRID, mat.mean(axis=0), mat.std(axis=0, ddof=1)):
        rows.append(dict(scenario=s, model=m, treatment=t, n_tasks=len(lst), fpr=round(x, 4),
                         tpr_mean=mean, tpr_sd=sd, auc_mean_tasks=auc.mean()))
roc = pd.DataFrame(rows).sort_values(['scenario', 'model', 'treatment', 'fpr'])
roc.round(6).to_csv(A / 'roc_curves.csv', index=False)

ops = pd.DataFrame(ops)
op = ops.groupby(['scenario', 'model', 'treatment']).agg(n_tasks=('fpr', 'size'), fpr_mean=('fpr', 'mean'),
                                                          tpr_mean=('tpr', 'mean'), fp_mean=('fp', 'mean'),
                                                          tp_mean=('tp', 'mean')).reset_index()
op.round(6).to_csv(A / 'roc_operating_points.csv', index=False)


def mcc(tp, fp, tn, fn):
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0


# Commits: o modelo com todos os atributos no limiar que dá o mesmo número de falsos positivos que a seleção tem no
# limiar fixo. Diagnóstico descritivo no teste, sem nenhuma escolha de modelo: separa o ganho de MCC da seleção na
# parte que viria só do deslocamento do ponto de operação (o completo nesse limiar) e na diferença entre as duas
# ordenações nesse ponto.
mf = []
for r in tasks:
    if r['scenario'] != 'commits':
        continue
    z = np.load(RES / 'predictions' / f"commits__{r['fold']}__{r['model']}__{r['seed']}.npz")
    y = z['y'] == 1
    for t in TREAT:
        c = r[t]
        assert abs(mcc(c['tp'], c['fp'], c['tn'], c['fn']) - c['mcc']) <= TOL
    k = r['hc']['fp']
    neg = np.sort(z['full_score'][~y])[::-1]          # escores dos negativos, do maior para o menor
    pred = z['full_score'] > neg[k] if k < len(neg) else np.ones(len(y), dtype=bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    mf.append(dict(model=r['model'], seed=r['seed'], fp_full_fixed=r['full']['fp'], mcc_full_fixed=r['full']['mcc'],
                   fp_hc=k, mcc_hc=r['hc']['mcc'], fp_full_matched=fp, tpr_full_matched=tp / (tp + fn),
                   tpr_hc=r['hc']['tp'] / (r['hc']['tp'] + r['hc']['fn']), mcc_full_matched=mcc(tp, fp, tn, fn)))
mf = pd.DataFrame(mf)
mf = mf.groupby('model').agg(n_tasks=('seed', 'size'), fp_full_fixed=('fp_full_fixed', 'mean'),
                             mcc_full_fixed=('mcc_full_fixed', 'mean'), fp_hc=('fp_hc', 'mean'),
                             fp_full_matched=('fp_full_matched', 'mean'), tpr_hc=('tpr_hc', 'mean'),
                             tpr_full_matched=('tpr_full_matched', 'mean'), mcc_hc=('mcc_hc', 'mean'),
                             mcc_full_matched=('mcc_full_matched', 'mean')).reset_index()
mf.round(6).to_csv(A / 'roc_full_at_selection_fp.csv', index=False)
pp = []
for (fold, m, t), lst in proj.items():
    mat = np.vstack([g for g, _ in lst])
    for x, mean in zip(GRID, mat.mean(axis=0)):
        pp.append(dict(fold=fold, model=m, treatment=t, n_tasks=len(lst), fpr=round(x, 4), tpr_mean=mean,
                       auc_mean_tasks=float(np.mean([a for _, a in lst]))))
pp = pd.DataFrame(pp).sort_values(['model', 'fold', 'treatment', 'fpr'])
pp.round(6).to_csv(A / 'roc_curves_classes_by_project.csv', index=False)


def br(v, _=None):
    return f'{v:g}'.replace('.', ',')


fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.3), sharex=True, sharey=True, layout='constrained')
for i, s in enumerate(SCEN):
    for k, m in enumerate(MODELS):
        ax = axes[i, k]
        ax.plot([0, 1], [0, 1], color=GRIDC, lw=1, zorder=1)
        ax.grid(color=GRIDC, lw=0.6, zorder=0)
        auc = {}
        for t in TREAT:
            g = roc[(roc.scenario == s) & (roc.model == m) & (roc.treatment == t)]
            auc[t] = f'{g.auc_mean_tasks.iloc[0]:.3f}'.replace('.', ',')
            o = op[(op.scenario == s) & (op.model == m) & (op.treatment == t)].iloc[0]
            if t == 'full':
                ax.plot(g.fpr, g.tpr_mean, color=INK2, lw=1.4, ls=(0, (4, 2)), zorder=3)
                if s == 'commits':   # nas classes, os pontos são mostrados por projeto, nas figuras do apêndice
                    ax.plot(o.fpr_mean, o.tpr_mean, 'o', ms=6.5, mfc='white', mec=INK2, mew=1.5, zorder=5)
            else:
                ax.plot(g.fpr, g.tpr_mean, color=COLOR[m], lw=1.8, zorder=4)
                if s == 'commits':
                    ax.plot(o.fpr_mean, o.tpr_mean, 'o', ms=6.5, mfc=COLOR[m], mec='white', mew=1.5, zorder=6)
        # Canto inferior direito: abaixo da diagonal, onde nenhuma curva passa.
        ax.text(0.97, 0.04, f'AUC média\n{TREAT_LABEL["full"]}: {auc["full"]}\n{TREAT_LABEL["hc"]}: {auc["hc"]}',
                ha='right', va='bottom', fontsize=7, color=INK, linespacing=1.35)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(br))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(br))
        if i == 0:
            ax.set_title(LABEL[m], fontsize=9.5, color=INK, loc='left')
    axes[i, 0].set_ylabel(f'{SCEN_LABEL[s]}\nTaxa de verdadeiros positivos', fontsize=8.5)
handles = [matplotlib.lines.Line2D([], [], color=INK2, lw=1.4, ls=(0, (4, 2))),
           matplotlib.lines.Line2D([], [], color=INK, lw=1.8),
           matplotlib.lines.Line2D([], [], ls='', marker='o', ms=6.5, mfc='white', mec=INK2, mew=1.5)]
fig.legend(handles, [TREAT_LABEL['full'], f'{TREAT_LABEL["hc"]} (cor do classificador)',
                     'Limiar fixo (ponto cheio: seleção)'], loc='outside upper center',
           ncols=3, frameon=False, fontsize=8, handlelength=2.6, labelcolor=INK)
fig.supxlabel('Taxa de falsos positivos', fontsize=9, color=INK)
fig.savefig(FIG / 'fig_roc.png', dpi=300, facecolor='white'); plt.close(fig)

PROJ = {'ant': 'Ant', 'camel': 'Camel', 'ivy': 'Ivy', 'jedit': 'jEdit', 'log4j': 'Log4j', 'lucene': 'Lucene',
        'synapse': 'Synapse', 'velocity': 'Velocity', 'xalan': 'Xalan', 'xerces': 'Xerces'}
for m in MODELS:
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.6), sharex=True, sharey=True, layout='constrained')
    for ax, fold in zip(axes.ravel(), VERSIONS):
        ax.plot([0, 1], [0, 1], color=GRIDC, lw=0.8, zorder=1)
        ax.grid(color=GRIDC, lw=0.5, zorder=0)
        txt = []
        for t in TREAT:
            g = pp[(pp.fold == fold) & (pp.model == m) & (pp.treatment == t)]
            o = ops[(ops.scenario == 'classes') & (ops.fold == fold) & (ops.model == m) & (ops.treatment == t)]
            if t == 'full':
                ax.plot(g.fpr, g.tpr_mean, color=INK2, lw=1.0, ls=(0, (3, 1.5)), zorder=3)
                ax.plot(o.fpr.mean(), o.tpr.mean(), 'o', ms=4.5, mfc='white', mec=INK2, mew=1.1, zorder=5)
            else:
                ax.plot(g.fpr, g.tpr_mean, color=COLOR[m], lw=1.3, zorder=4)
                ax.plot(o.fpr.mean(), o.tpr.mean(), 'o', ms=4.5, mfc=COLOR[m], mec='white', mew=1.1, zorder=6)
            txt.append(f'{g.auc_mean_tasks.iloc[0]:.3f}'.replace('.', ','))
        ax.text(0.96, 0.04, f'AUC\n{txt[0]} / {txt[1]}', ha='right', va='bottom', fontsize=6, color=INK, linespacing=1.3)
        ax.set_title(PROJ[fold], fontsize=7.5, color=INK, loc='left', pad=2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=6.5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(br))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(br))
    fig.legend(handles, [TREAT_LABEL['full'], f'{TREAT_LABEL["hc"]} ({LABEL[m].lower() if m != "SVM" else "SVM linear"})',
                         'Limiar fixo (ponto cheio: seleção)'], loc='outside upper center', ncols=3, frameon=False,
               fontsize=7, handlelength=2.4, labelcolor=INK)
    fig.supxlabel('Taxa de falsos positivos', fontsize=8, color=INK)
    fig.supylabel('Taxa de verdadeiros positivos', fontsize=8, color=INK)
    fig.savefig(FIG / f'fig_roc_classes_{m}.png', dpi=300, facecolor='white'); plt.close(fig)

print(f'{len(check)} AUC conferidas contra tasks/; maior diferença {check["diff"].max():.2e}')
print('Rótulos conferidos contra data/' if ref is not None else 'data/ ausente: rótulos não conferidos')
summary = roc.groupby(['scenario', 'model', 'treatment']).agg(n_tasks=('n_tasks', 'first'),
                                                               auc_mean_tasks=('auc_mean_tasks', 'first'))
print(summary.round(4).to_string())
print('Pontos de operação no limiar fixo (média das tarefas):')
print(op.round(4).to_string(index=False))
print('Saídas:', A / 'roc_curves.csv', A / 'roc_auc_check.csv', A / 'roc_operating_points.csv',
      A / 'roc_full_at_selection_fp.csv', A / 'roc_curves_classes_by_project.csv', FIG / 'fig_roc.png', *(FIG / f'fig_roc_classes_{m}.png' for m in MODELS))
