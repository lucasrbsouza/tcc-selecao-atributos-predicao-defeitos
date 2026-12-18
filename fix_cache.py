"""Prepara o cache de avaliações para retomar uma execução interrompida.

Uso: python fix_cache.py <pasta de resultados>      (por exemplo, results_final ou results_final/nohadoop)

Cada avaliação é gravada como uma linha JSON em <pasta>/eval_cache/*.jsonl. Se a execução parar no meio de uma
gravação, a última linha fica incompleta, e a retomada falharia ao lê-la (ou emendaria a próxima avaliação nela).
Para cada arquivo:
  - se a última linha não for um registro JSON válido, ela é descartada;
  - se o arquivo não terminar em quebra de linha, a quebra é acrescentada;
  - se houver uma linha inválida antes da última, nada é consertado em nenhum arquivo: o script informa onde está
    o problema e termina com código 1.
Rode-o só com a execução parada. Ele se recusa a mexer em results/ (versão defendida).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def valida(linha):
    try:
        return isinstance(json.loads(linha), dict)
    except ValueError:
        return False


def examinar(arquivo):
    """Devolve (novo conteúdo ou None se já está bom, descrição da mudança, linhas inválidas antes da última)."""
    dados = arquivo.read_bytes()
    if not dados:
        return None, '', []
    termina = dados.endswith(b'\n')
    linhas = dados.split(b'\n')
    if termina:
        linhas = linhas[:-1]
    cheias = [i for i, l in enumerate(linhas) if l.strip()]
    if not cheias:
        return None, '', []
    ultima = cheias[-1]
    invalidas = [i + 1 for i in cheias[:-1] if not valida(linhas[i])]
    if invalidas:
        return None, '', invalidas
    if not valida(linhas[ultima]):
        mantidas = linhas[:ultima]
        novo = b''.join(l + b'\n' for l in mantidas)
        return novo, f'última linha (linha {ultima + 1}, {len(linhas[ultima])} bytes) descartada', []
    if not termina:
        return dados + b'\n', 'quebra de linha acrescentada no fim', []
    return None, '', []


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    pasta = Path(sys.argv[1]).resolve()
    protegida = (ROOT / 'results').resolve()
    if pasta == protegida or protegida in pasta.parents:
        sys.exit('recusado: results/ guarda a versão defendida e não pode ser alterada')
    cache = pasta / 'eval_cache'
    if not cache.is_dir():
        sys.exit(f'pasta não encontrada: {cache}')
    arquivos = sorted(cache.glob('*.jsonl'))
    plano, erros = [], 0
    for f in arquivos:
        novo, descricao, invalidas = examinar(f)
        if invalidas:
            erros += 1
            print(f'ERRO {f.name}: linha(s) inválida(s) antes da última: {invalidas}')
        elif novo is not None:
            plano.append((f, novo, descricao))
    if erros:
        print(f'{erros} arquivo(s) com linha inválida no meio; nada foi alterado.')
        sys.exit(1)
    for f, novo, descricao in plano:
        tmp = f.with_name(f.name + '.tmp')
        with open(tmp, 'wb') as fh:
            fh.write(novo)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, f)
        print(f'{f.name}: {descricao}')
    print(f'{len(arquivos)} arquivo(s) examinado(s); {len(plano)} corrigido(s).')


if __name__ == '__main__':
    main()
