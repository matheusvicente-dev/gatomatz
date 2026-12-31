# GatoMatz 🐈

Um gato Maine Coon em 3D que mora na área de trabalho do Windows. Ele passeia, dorme, se lambe, brinca com novelo, caça borboleta, escala o canto da tela, espia da borda, entra na caixa de papelão, come no potinho, busca a bolinha, pula sobre a barra de tarefas e reage ao seu mouse.

<p align="center"><img src="documentos/gatomatz.webp" alt="Seis animações do GatoMatz: pendurado no topo da tela, entrando e saindo da caixa de papelão, caçando borboleta, andando, brincando com novelo e dormindo" width="588"></p>

## Baixar

### [⬇️ Baixar GatoMatz.exe](https://github.com/matheusvicente-dev/gatomatz/releases/latest/download/GatoMatz.exe)

Para Windows 10 ou 11 (64 bits). É um arquivo só, não precisa instalar nada:

1. Salve o `GatoMatz.exe` em uma pasta fixa, como *Documentos*.
2. Dê dois cliques. O gato aparece em poucos segundos.

> **O Windows mostrou "O Windows protegeu o computador"?** Isso acontece porque o programa não tem assinatura digital paga. Clique em **Mais informações** e depois em **Executar assim mesmo**. O código inteiro está aqui para quem quiser conferir.

## Como usar

| Faça isto | O que acontece |
|---|---|
| Passar o mouse no gato | Ele ronrona, se espreguiça, fica curioso ou tenta pegar o cursor |
| Clicar no gato | Ele mia, pula, mostra a barriga ou dá uma bênção felina |
| Segurar e arrastar | Ele balança pendurado na sua mão e vai encostando as patas quando você o abaixa até o chão |
| Soltar no ar | Ele cai e se vira para cair de pé |
| Jogar com o mouse | Ele voa com o embalo e bate na borda da tela |
| Sacudir | Ele fica tonto |
| Mexer o mouse perto do chão | Às vezes ele se abaixa, mira e dá o bote no cursor |
| Digitar | Ele vem fazer companhia em cima da janela onde você escreve, quieto. Se estiver tapando a linha, sai da frente |
| Menu → **Comida** | Aparece um potinho. Ele vai até lá, come tudo e depois se lambe |
| Menu → **Bolinha** | Ele espera a bolinha parar, vai buscar e traz de volta. Clique nela para jogar de novo |
| Menu → **Laser** | O mouse vira um ponto vermelho e ele corre atrás. Escolha *Laser* de novo para desligar |
| Botão direito no gato | Abre o menu |
| Clicar no ícone perto do relógio | Chama o gato para a frente das janelas, ou manda de volta |

No menu você escolhe:

- **Modo**: passear pela tela toda ou ficar só no chão da tela. Nos dois, ele pula em cima das janelas abertas; na tela toda, também se pendura no topo
- **Tamanho**: pequeno, médio, grande ou automático
- **Fluidez**: 24, 30, 60, 120 ou 144 quadros por segundo (menos quadros gasta menos processador)
- **Ficar Parado**, **Mostrar falas**, **Companhia ao digitar**, **Iniciar com o Windows** e **Avisar atualizações**
- **Sons**: miado, ronronar, comida e bolinha, só quando você interage com ele
- **Lembrete de pausa**: depois de 50 minutos seguidos no computador, ele sugere água ou um descanso (precisa de *Mostrar falas* ligado)
- **Nome e aniversário**: ele se chama Matz, mas você pode trocar. No seu aniversário, no Natal e no Ano Novo ele dá parabéns
- **Atualizações**: verifica no GitHub (no máximo uma vez por dia, se *Avisar atualizações* estiver ligado, ou quando você clicar no menu) se saiu uma versão nova e abre a página de download quando você escolher

De manhã ele dá bom dia, e à noite dorme bem mais.

**Para remover:** desligue *Iniciar com o Windows*, escolha *Fechar gatinho* e apague o `GatoMatz.exe`. As preferências ficam em `%APPDATA%\GatoMatz`, que também pode ser apagada.

O GatoMatz não coleta nenhum dado. A única consulta à internet é checar no GitHub o número da última versão lançada (pode ser desligada em *Avisar atualizações* no menu). Para andar em cima das janelas, ele só olha a posição delas, nunca o título nem o conteúdo. Para saber onde você está digitando, ele só olha a posição do cursor de texto, nunca as teclas nem o que está escrito. Para o lembrete de pausa, ele só pergunta ao Windows há quanto tempo o mouse e o teclado estão parados. O nome e o aniversário ficam só no seu computador, em `%APPDATA%\GatoMatz`.

## O que tem em cada pasta

| Pasta | Conteúdo |
|---|---|
| [`programa/`](programa) | O aplicativo em Python. Começa em `main.py` |
| [`imagens/`](imagens) | Os quadros do gato em três tamanhos, os ícones de reação e o ícone do programa |
| [`sons/`](sons) | O miado, o ronronar e os outros sons |
| [`estudio-3d/`](estudio-3d) | Os scripts do Blender que esculpem, animam e fotografam o gato |
| [`testes/`](testes) | Os testes automáticos |
| [`ferramentas/`](ferramentas) | Os scripts que geram o `GatoMatz.exe` e redesenham os quadros do gato |
| [`documentos/`](documentos) | A imagem desta página |

<details>
<summary><b>Para quem programa</b></summary>

Precisa de Windows e Python 3.11 ou mais novo.

```bat
pip install pillow
python programa/main.py
python -m unittest discover -s testes
```

- `python programa/main.py --help` mostra as opções: `--size`, `--mode`, `--fps`, `--stationary`, `--no-bubbles`, `--demo-state` e `--no-tray`.
- `python programa/install_shortcuts.py` cria os atalhos no Menu Iniciar, na Área de Trabalho e na inicialização do Windows.
- `pip install pyinstaller` e `python ferramentas/criar_exe.py` geram o `GatoMatz.exe`.

Arquivos do `programa/`:

- `main.py`: a janela transparente, o mouse e o laço de até 144 quadros por segundo
- `brain.py`: o que o gato decide fazer, com pulos, quedas e reações
- `transitions.py`: escolhe os clipes de passagem entre as poses (em pé, sentado, deitado)
- `sprites.py`: lê os quadros de `imagens/` só quando são necessários
- `routine.py`: a hora do dia, as datas especiais e o lembrete de pausa
- `sounds.py`: toca os sons
- `updates.py`: verifica se saiu versão nova no GitHub Releases via WinHTTP
- `ui_menu.py`, `win_tray.py`, `win_window.py`, `win_screen.py`: menu, ícone perto do relógio, janela e barra de tarefas

O gato tem 35 animações e 48 transições, feitas a 144 quadros por segundo no Blender 5.3. Para gerar as imagens de novo:

```bat
blender -b --factory-startup --python-exit-code 1 -P estudio-3d/cat3d.py -- anims estudio-3d/renders 272 64
python estudio-3d/pack.py
```

</details>

## Licença

© 2026 matheusvicente-dev. Você pode baixar, usar e compartilhar de graça. Não pode vender nem publicar versões modificadas sem autorização. Veja [LICENSE](LICENSE).
