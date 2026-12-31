"""Gera os sons do gato (pasta sons/) e confere cada arquivo.

Os sons são calculados pelo earshot 1.0.0 (código MIT, https://github.com/Leonxlnx/earshot) a partir
de números aprendidos de gravações CC0 (domínio público) do BigSoundBank. Nenhuma gravação é copiada.

Uso, com o Python onde o earshot[listen] está instalado (o librosa vem junto):
    python ferramentas/gerar_sons.py            gera e confere
    python ferramentas/gerar_sons.py --conferir só confere os arquivos que já existem
"""
import functools
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

TAXA = 44100
PICO_DB = -12.0
ALVO_DB = {"ronronar": -27.0, "comer": -28.0, "bolinha": -26.0}  # os que repetem ficam mais baixos
ALVO_MIADO_DB = -22.0
PASTA = Path(__file__).resolve().parent.parent / "sons"
LACOS = ("ronronar", "comer")
# segundos (mínimo, máximo) e brilho máximo (centro do espectro, em Hz)
LIMITES = {"miau1": (0.4, 1.05, 1800), "miau2": (0.4, 1.05, 1800), "miau3": (0.4, 1.05, 1800),
           "ronronar": (6, 8.5, 1300), "comer": (3, 4.5, 2600), "bolinha": (0.2, 1, 1500)}


@functools.lru_cache(maxsize=None)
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


def suave(x, hz):
    return sosfiltfilt(butter(2, hz, fs=TAXA, output="sos"), x)


def voz(x, ar, forma, grave):
    """Separa a voz (harmônicos) do chiado e remonta com menos chiado e o desenho m-i-au mais claro.

    ar: quanto do chiado fica; forma: força do desenho da boca; grave: dB a mais na nota principal.
    """
    import librosa
    nota, tem_voz, _ = librosa.pyin(x.astype("f4"), fmin=250, fmax=1000, sr=TAXA, frame_length=2048, hop_length=256)
    onde = np.flatnonzero(tem_voz)
    f0 = suave(np.interp(np.arange(len(x)), onde * 256, nota[onde]), 20)
    for _ in range(2):  # afina a nota pela fase do próprio som
        giro = np.exp(-2j * np.pi * np.cumsum(f0) / TAXA)
        c = suave((x * giro).real, 40) + 1j * suave((x * giro).imag, 40)
        desvio = np.angle(c[1:] * np.conj(c[:-1])) * TAXA / (2 * np.pi)
        peso = abs(c[1:]) ** 2 + 1e-9
        f0[1:] += np.clip(suave(desvio * peso, 12) / np.maximum(suave(peso, 12), 1e-9), -25, 25)

    fase = 2 * np.pi * np.cumsum(f0) / TAXA
    u = np.linspace(0, 1, len(x))
    boca1 = np.interp(u, [0, .12, .3, .55, .8, 1], [450, 600, 1000, 1250, 950, 600])  # m, i, a, u
    boca2 = np.interp(u, [0, .12, .3, .55, .8, 1], [1500, 2300, 2700, 2000, 1450, 1100])
    puro, novo = np.zeros(len(x)), np.zeros(len(x))
    for k in range(1, int(9000 / f0.min()) + 1):
        giro = np.exp(-1j * k * fase)
        c = suave((x * giro).real, 28) + 1j * suave((x * giro).imag, 28)
        harmonico = 2 * (c * np.conj(giro)).real * (k * f0 < 9000)
        realce = (9 * np.exp(-((k * f0 - boca1) / 350) ** 2) + 8 * np.exp(-((k * f0 - boca2) / 450) ** 2)
                  + 3 * (k * f0 > 900) + grave * (k == 1))
        puro += harmonico
        novo += harmonico * 10 ** (forma * realce / 20)
    return novo * np.sqrt((puro ** 2).sum() / (novo ** 2).sum()) + ar * (x - puro)


def miau(semente, inicio, fim, tom, entra, sai, ar=0.45, forma=1.0, grave=4.0, corte=0.03, firme=0.0):
    """inicio e fim em segundos da tomada original; tom em semitons (mais grosso = mais comprido).

    corte: tira o começo mais baixo que isso; firme: levanta as partes fracas, para o miado começar logo.
    """
    passo = 2 ** (tom / 12)
    x = tomada("cat/meow", semente, tom)[int(inicio / passo * TAXA):int(fim / passo * TAXA)]
    x = voz(x, ar, forma, grave)
    x = x[int(np.argmax(abs(x) > corte * abs(x).max())):]
    forca = np.sqrt(np.maximum(suave(x * x, 12), 0))
    return pontas(x * (forca / forca.max() + 0.05) ** -firme, entra, sai)


def ronronar():
    """Pulsos graves, um a um, tirados do ronronado: cada um com tempo, força e timbre um pouco diferentes."""
    sorte = np.random.default_rng(3)
    n = 8 * TAXA
    laco = np.zeros(n)
    tam, ataque = int(0.085 * TAXA), 0.012
    k = np.arange(tam) / TAXA
    molde = np.where(k < ataque, np.sin(np.pi * k / ataque / 2) ** 2, np.exp(-(k - ataque) / 0.022))
    molde *= np.minimum(1, (tam / TAXA - k) / 0.01)
    # começo, duração, força, pulsos por segundo, tom, trecho: inspira, expira, inspira, expira
    for sopro, (inicio, dura, forca, ritmo, tom, trecho) in enumerate((
            (0.0, 1.83, 0.65, 26.5, 1.0, 0.0), (1.85, 2.23, 1.0, 23.5, -1.0, 1.1),
            (4.1, 1.68, 0.58, 27.0, 1.3, 0.0), (5.8, 2.18, 0.92, 24.0, -0.8, 2.3))):
        fonte = passa(tomada("cat/purr", sopro % 3, dur=5.0)[:int(4.3 * TAXA)], "highpass", 50)
        energia = suave(fonte ** 2, 60)
        t = deriva = 0.0
        while t < dura:
            u = t / dura
            sopra = np.sin(np.pi * min(1, u / 0.3) / 2) * np.cos(np.pi * max(0, (u - 0.6) / 0.4) / 2) ** 0.8
            centro = int(np.clip(trecho + t % 1.0 + sorte.normal(0, 0.035), 0.03, 4.0) * TAXA)
            janela = int(0.02 * TAXA)
            pulso = centro - janela + int(np.argmax(energia[max(0, centro - janela):centro + janela]))
            pulso = max(0, pulso - int(ataque * TAXA))
            g = np.interp(pulso + np.arange(tam) * 2 ** (tom / 12), np.arange(len(fonte)), fonte) * molde
            g *= max(sopra, 0.2) * forca * 10 ** (np.clip(sorte.normal(0, 1.5), -3, 3) / 20) / np.sqrt((g * g).sum())
            np.add.at(laco, (int((inicio + t) * TAXA) + np.arange(tam)) % n, g)
            deriva = 0.8 * deriva + sorte.normal(0, 0.025)
            t += (1 + deriva + sorte.normal(0, 0.05)) / ritmo
    dois = passa(np.tile(laco, 2), "lowpass", 4500)
    # reforço acima de 300 Hz: caixa de notebook não toca o grave
    return (dois + 1.5 * passa(dois, "highpass", 300, 1))[n:]


def comer():
    """Mastigar abafado, 4 s, cada mordida diferente; o que passa do fim volta para o começo."""
    sorte = np.random.default_rng(5)
    n = 4 * TAXA
    laco = np.zeros(n)
    mordidas = [tomada("apple/bite", s) for s in range(6)]
    pausas = sorte.uniform(0.85, 1.15, 10)
    pausas[5] *= 1.25
    miolo = int(0.03 * TAXA)
    for quando in np.append(0, np.cumsum(pausas)[:-1]) / pausas.sum() * 4:
        b = mordidas[sorte.integers(6)]
        b = np.interp(np.arange(0, len(b) - 1, 2 ** (sorte.uniform(-2.5, 1.5) / 12)), np.arange(len(b)), b)
        c = int(np.argmax(np.convolve(b * b, np.ones(2000), "same")))
        b = b[max(0, c - int(0.13 * TAXA)):c + int(0.13 * TAXA)]
        farelo = np.zeros(int(0.24 * TAXA))
        for _ in range(int(sorte.integers(9, 17))):
            s = mordidas[sorte.integers(6)]
            energia = np.convolve(s * s, np.ones(miolo), "valid")
            i = sorte.choice(len(energia), p=energia / energia.sum())
            s = s[i:i + miolo] * np.hanning(miolo)
            j = int(sorte.beta(1.8, 2) * (len(farelo) - miolo))
            farelo[j:j + miolo] += s / abs(s).max() * 10 ** (-sorte.uniform(0, 12) / 20)
        for x, atraso in ((pontas(b / np.sqrt((b * b).mean()), 0.045, 0.1), 0), (pontas(1.6 * farelo, 0.03, 0.08), 0.05)):
            lugar = (int((quando + atraso) * TAXA) + np.arange(len(x))) % n
            np.add.at(laco, lugar, x * sorte.uniform(0.7, 1))
    tres = passa(passa(np.tile(laco, 3), "highpass", 140), "lowpass", 2400)
    forca = np.sqrt(np.maximum(suave(tres * tres, 60), 1e-9))
    tres = tres * (forca / forca.max() + 0.03) ** -0.55  # amansa os estalos
    return passa(tres, "lowpass", 3800, 1)[n:2 * n]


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
    "miau1": lambda: miau(2, 0.0, 0.84, -3, 0.015, 0.20, ar=0.6, corte=0.003),
    "miau2": lambda: miau(0, 0.0, 0.76, -5, 0.015, 0.25, ar=0.6, forma=0.8, firme=0.3),
    "miau3": lambda: miau(3, 0.42, 1.24, -3.5, 0.015, 0.25, firme=0.5),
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
        espectro = abs(np.fft.rfft(x))
        brilho = (espectro * np.fft.rfftfreq(len(x), 1 / TAXA)).sum() / espectro.sum()
        curto, longo, claro = LIMITES[nome]
        print(f"{nome:9} {len(x) / TAXA:.3f} s  pico {pico:6.1f}  rms {rms:6.1f}  volume {volume(x):6.1f} dB  brilho {brilho:4.0f} Hz", end="")
        assert curto <= len(x) / TAXA <= longo and brilho < claro, nome
        assert -16 < pico < -11.5, nome
        if nome in LACOS:
            salto, passo = abs(x[0] - x[-1]), abs(np.diff(x))
            print(f"  emenda {salto:.5f} (salto típico {np.median(passo):.5f}, 99% {np.percentile(passo, 99):.5f})")
            assert salto <= np.percentile(passo, 99), nome
            quebra = abs(np.diff(x, 2))  # a inclinação também tem de continuar
            assert abs((x[1] - x[0]) - (x[0] - x[-1])) <= np.percentile(quebra, 99.5), nome
        else:
            print(f"  começa em {comeco * 1000:.0f} ms")
            assert comeco < 0.03 and max(abs(x[0]), abs(x[-1])) < 0.002, nome
    assert total < 1.8e6
    print(f"total {total / 1e6:.2f} MB")


if __name__ == "__main__":
    if "--conferir" not in sys.argv:
        PASTA.mkdir(exist_ok=True)
        for nome, fazer in SONS.items():
            gravar(nome, fazer())
    conferir()
