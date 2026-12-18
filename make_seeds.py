"""Gera as cinco sementes da versão final e grava o registro em seeds_final.json.

Método: numpy.random.SeedSequence sem argumento, que lê 128 bits de entropia do sistema operacional; as cinco
sementes são o primeiro inteiro sem sinal de 32 bits de cada um dos cinco filhos (spawn(5)) dessa sequência.
O arquivo guarda a entropia, de modo que qualquer pessoa pode refazer a derivação (run_experiment.seeds_final
faz isso a cada execução e confere o resultado).

Este script roda uma única vez. Ele se recusa a rodar se seeds_final.json já existir.

Uso: python make_seeds.py
"""
import datetime
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DESTINO = ROOT / 'seeds_final.json'
N_SEMENTES = 5

# Vetor de teste da derivação (entropia fictícia, usada só para conferir a função).
ENTROPIA_TESTE = 12345678901234567890
SEMENTES_TESTE = [43810845, 165732939, 1482739738, 3875596066, 636904978]

METODO = ('numpy.random.SeedSequence() sem argumento (128 bits de entropia do sistema operacional); '
          'sementes = [int(c.generate_state(1, dtype=np.uint32)[0]) for c in ss.spawn(5)]')


def derivar(entropia):
    """Sementes derivadas de uma entropia conhecida (a mesma conta de run_experiment.seeds_final)."""
    return [int(c.generate_state(1, dtype=np.uint32)[0])
            for c in np.random.SeedSequence(int(entropia)).spawn(N_SEMENTES)]


def gerar(destino=DESTINO, entropia=None):
    """Gera e grava o registro. entropia=None usa a entropia do sistema operacional (uso real);
    um valor explícito serve apenas para testar o script fora do repositório."""
    destino = Path(destino)
    if destino.exists():
        sys.exit(f'{destino.name} já existe: as sementes finais são geradas uma única vez.')
    assert derivar(ENTROPIA_TESTE) == SEMENTES_TESTE, 'a derivação não reproduz o vetor de teste'
    ss = np.random.SeedSequence(entropia)
    sementes = [int(c.generate_state(1, dtype=np.uint32)[0]) for c in ss.spawn(N_SEMENTES)]
    if len(set(sementes)) != N_SEMENTES:
        sys.exit(f'sementes repetidas {sementes}: nada foi gravado.')
    assert derivar(ss.entropy) == sementes, 'a entropia gravada não reproduz as sementes'
    registro = dict(
        entropy=str(ss.entropy),
        seeds=sementes,
        method=METODO,
        date=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        python=platform.python_version(),
        numpy=np.__version__,
    )
    with open(destino, 'x') as fh:  # 'x': falha se o arquivo tiver surgido nesse meio-tempo
        fh.write(json.dumps(registro, indent=2, ensure_ascii=False) + '\n')
    return registro


if __name__ == '__main__':
    reg = gerar()
    print(json.dumps(reg, indent=2, ensure_ascii=False))
