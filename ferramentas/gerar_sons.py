"""Gera os sons do gato (pasta sons/) e confere cada arquivo.

Os sons são calculados pelo earshot 1.0.0 (código MIT, https://github.com/Leonxlnx/earshot) a partir
de números aprendidos de gravações CC0 (domínio público) do BigSoundBank. Nenhuma gravação é copiada.

Uso, com o Python onde o earshot está instalado:
    python ferramentas/gerar_sons.py            gera e confere
    python ferramentas/gerar_sons.py --conferir só confere os arquivos que já existem
"""
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

TAXA = 44100
PICO_DB = -12.0
ALVO_DB = {"ronronar": -27.0, "comer": -26.0, "bolinha": -26.0}  # os que repetem ficam mais baixos
ALVO_MIADO_DB = -22.0
PASTA = Path(__file__).resolve().parent.parent / "sons"
LACOS = ("ronronar", "comer")


def tomada(desenho, semente=0, tom=0.0, **opcoes):
    """Um som do catálogo do earshot, mono, em 44100 Hz. tom: semitons (como fita: mais agudo = mais curto)."""
    import soundfile
    from earshot.make import make
    with tempfile.TemporaryDirectory() as pasta:
        feito = make(sound=desenho, out=str(Path(pasta) / "s.wav"), seed=semente, mono=True, **opcoes)
        x, taxa = soundfile.read(feito["files"][0], always_2d=True)
    x = resample_poly(x.mean(axis=1), 147, 160)  # 48000 -> 44100
    assert taxa == 48000
    if tom:
        passo = 2 ** (tom / 12)
        x = np.interp(np.arange(0, len(x) - 1, passo), np.arange(len(x)), x)
    return x


def passa(x, tipo, hz, ordem=2):
    return sosfilt(butter(ordem, hz, tipo, fs=TAXA, output="sos"), x)


def pontas(x, entra, sai):
    """Entrada e saída suaves (segundos), para não estalar."""
    x = x.copy()
    a, b = int(entra * TAXA), int(sai * TAXA)
    x[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return x


def miau(semente, inicio, fim, entra, sai, tom=0.0, grave=5000):
    x = tomada("cat/meow", semente, tom)[int(inicio * TAXA):int(fim * TAXA)]
    # aproxima as partes fortes das fracas: miado manso, sem grito
    forca = np.sqrt(np.maximum(sosfiltfilt(butter(2, 12, fs=TAXA, output="sos"), x * x), 1e-8))
    x = x * (forca / forca.max() + 0.05) ** -0.35
    return pontas(passa(x, "lowpass", grave), entra, sai)


def ronronar():
    x = passa(tomada("cat/purr", 0, dur=5.0), "lowpass", 12000)[:int(4.55 * TAXA)]
    emenda = int(0.25 * TAXA)
    n = len(x) - emenda
    laco = x[:n].copy()
    sobe = np.sin(np.linspace(0, np.pi / 2, emenda, endpoint=False))
    laco[:emenda] = laco[:emenda] * sobe + x[n:] * np.cos(np.linspace(0, np.pi / 2, emenda, endpoint=False))

    def envelope(hz):  # circular: o laço é repetido três vezes e fica o do meio
        e = sosfiltfilt(butter(2, hz, fs=TAXA, output="sos"), np.tile(abs(laco), 3))[n:2 * n]
        return np.maximum(e, 1e-4)

    # a respiração já está na gravação; aqui entra o tremor de 25 batidas por segundo, um pouco irregular
    sorte = np.random.default_rng(1)
    t = np.arange(n) / n
    batidas = round(25 * n / TAXA)  # número inteiro, para o laço fechar
    fase = batidas * t + 0.9 * np.sin(4 * np.pi * t) / (2 * np.pi)
    fase += 0.1 * sum(np.sin(2 * np.pi * (k * t + sorte.random())) for k in range(5, 40)) / np.sqrt(35)
    forca = 10 ** (-4 * sorte.random(batidas) / 20)
    forca = np.interp(fase % batidas, np.arange(batidas + 1), np.append(forca, forca[0]))
    batida = forca * np.exp(2.2 * (np.cos(2 * np.pi * fase) - 1))
    return laco * envelope(45) ** -0.2 * envelope(2.5) ** 0.17 * (0.35 + batida)


def graos(ritmo, dur, sorte):
    """Estalinhos: pedaços de 30 ms das mordidas, soltos ao acaso."""
    n = int(0.03 * TAXA)
    x = np.zeros(int(dur * TAXA) + n)
    mordidas = [tomada("apple/bite", s, tom=4) for s in range(4)]
    for _ in range(int(ritmo * dur)):
        b = mordidas[sorte.integers(4)]
        forca = np.convolve(b * b, np.ones(n), "valid")
        i = sorte.choice(len(forca), p=forca / forca.sum())
        pedaco = b[i:i + n] * np.sqrt(np.hanning(n))
        j = int(sorte.beta(1.6, 2.2) * dur * TAXA)
        x[j:j + n] += pedaco / abs(pedaco).max() * 10 ** (-sorte.uniform(0, 14) / 20)
    return x


def comer():
    """Três mordidas por segundo; o que passa do fim volta para o começo, então o laço não tem emenda."""
    sorte = np.random.default_rng(9)
    laco = np.zeros(TAXA)

    def poe(x, quando, ganho):
        np.add.at(laco, (int(quando * TAXA) + np.arange(len(x))) % TAXA, x * ganho)

    for k, (quando, ganho) in enumerate(((0.0, 1.0), (0.33, 0.7), (0.66, 0.9))):
        x = tomada("apple/bite", k, tom=2)
        poe(x / abs(x).max(), quando, ganho)
        poe(graos(90, 0.2, sorte), quando + 0.06, 0.5)
    tres = np.tile(laco, 3)
    return passa(passa(tres, "highpass", 180), "lowpass", 6000)[TAXA:2 * TAXA]


def bolinha():
    x = np.zeros(int(0.85 * TAXA))
    for k, (quando, ganho) in enumerate(((0.0, 1.0), (0.27, 0.5), (0.46, 0.27), (0.59, 0.14), (0.68, 0.07))):
        b = tomada("ball/bounce", k, tom=7 + 0.4 * k)
        b = passa(b / abs(b).max(), "lowpass", 2600 - 300 * k) * ganho
        i = int(quando * TAXA)
        b = b[:len(x) - i]
        x[i:i + len(b)] += b
    return pontas(x, 0.001, 0.05)


SONS = {
    "miau1": lambda: miau(2, 0.0, 0.85, 0.03, 0.20),
    "miau2": lambda: miau(0, 0.2, 1.0, 0.05, 0.30, tom=-2),
    "miau3": lambda: miau(3, 0.3, 1.25, 0.06, 0.30),
    "ronronar": ronronar,
    "comer": comer,
    "bolinha": bolinha,
}


def volume(x):
    """Volume percebido aproximado (dB): RMS dos 200 ms mais fortes, com menos peso para os graves."""
    y = passa(np.tile(x, 2) if len(x) > TAXA else x, "highpass", 150, 1) ** 2
    j = int(0.2 * TAXA)
    return 10 * np.log10(np.convolve(y, np.ones(j) / j, "valid").max())


def gravar(nome, x):
    x = x - x.mean() if nome in LACOS else x
    # iguala o volume; o que passaria do pico é arredondado, no máximo 6 dB
    pico, alvo = 10 ** (PICO_DB / 20), ALVO_DB.get(nome, ALVO_MIADO_DB)
    x = x / abs(x).max() * pico
    for ganho in np.arange(-4, 6.1, 0.25):
        y = pico * np.tanh(x * 10 ** (ganho / 20) / pico)
        if volume(y) >= alvo:
            break
    x = y
    with wave.open(str(PASTA / f"{nome}.wav"), "wb") as w:
        w.setparams((1, 2, TAXA, 0, "NONE", ""))
        w.writeframes(np.round(x * 32767).astype("<i2").tobytes())


def conferir():
    total = 0
    for nome in SONS:
        arquivo = PASTA / f"{nome}.wav"
        total += arquivo.stat().st_size
        with wave.open(str(arquivo), "rb") as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, TAXA), nome
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768
        pico = 20 * np.log10(abs(x).max())
        rms = 20 * np.log10(np.sqrt(np.mean(x * x)))
        comeco = int(np.argmax(abs(x) > 10 ** (-50 / 20))) / TAXA
        print(f"{nome:9} {len(x) / TAXA:.3f} s  pico {pico:6.1f}  rms {rms:6.1f}  volume {volume(x):6.1f} dB", end="")
        assert -16 < pico < -11.5, nome
        if nome in LACOS:
            salto, passo = abs(x[0] - x[-1]), abs(np.diff(x))
            print(f"  emenda {salto:.5f} (salto típico {np.median(passo):.5f}, 99% {np.percentile(passo, 99):.5f})")
            assert salto <= np.percentile(passo, 99), nome
        else:
            print(f"  começa em {comeco * 1000:.0f} ms")
            assert comeco < 0.03 and max(abs(x[0]), abs(x[-1])) < 0.002, nome
    with wave.open(str(PASTA / "comer.wav"), "rb") as w:
        assert w.getnframes() == TAXA
    print(f"total {total / 1e6:.2f} MB")


if __name__ == "__main__":
    if "--conferir" not in sys.argv:
        PASTA.mkdir(exist_ok=True)
        for nome, fazer in SONS.items():
            gravar(nome, fazer())
    conferir()
