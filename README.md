# CJKE_SRT_Generator

[![CI Test Suite](https://github.com/carlosjrgit/CJKE_SRT_Generator/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosjrgit/CJKE_SRT_Generator/actions)
![Version](https://img.shields.io/badge/version-2.2.0-orange)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-Proprietary-lightgrey)

Aplicativo desktop em Python (PySide6) para gerar legendas `.srt` a partir de vídeos e áudios em **Japonês (JA)**, **Chinês (ZH)**, **Coreano (KO)** e **Inglês (EN)**, com tradução opcional para **Português (pt-BR)** via API.

O áudio é decodificado em streaming por blocos via FFmpeg direto na RAM, sem gerar arquivos `.wav` temporários em disco, o que permite rodar vídeos longos (4h+) e arquivos grandes sem estourar memória.

## Interface

### Tela inicial
![Aba de Transcrição](docs/screenshots/transcription_tab.png)

### Transcrição em andamento
![Transcrição Ativa](docs/screenshots/transcription_active.png)

### Aba Sobre
![Aba Sobre](docs/screenshots/about_tab.png)

## Sobre o objetivo do programa

Áudios reais costumam ter fala baixa, cochichos, música alta, ruído ambiente, falas sobrepostas e sotaques regionais. O programa não substitui revisão humana: ele serve para automatizar a parte mais demorada da legendagem (marcação de timestamps, transcrição inicial e tradução base) e entregar um `.srt` já sincronizado para ajustes finais.

## O que o programa faz

### Transcrição e áudio
- **Decodificação em streaming (FFmpeg):** extrai blocos de 4 minutos em 16 kHz mono com `highpass=f=80`, preservando o áudio cru para o modelo ASR.
- **Detecção de fala (Silero VAD v6 ONNX):**
  - Reseta o estado LSTM a cada 15 s (com 5 s de sobreposição) para evitar perda de sensibilidade em cenas longas com ruído contínuo.
  - Aplica ganho limitado (máx. +10 dB, piso -50 dB) apenas na cópia usada pelo VAD para captar diálogos cochichados/sussurrados, mantendo o áudio original sem amplificação de chiado na transcrição.
  - Limita as janelas de fala a 12 s para evitar truncamento no final de falas longas.
- **Modelos ASR (`faster-whisper` / CTranslate2):**
  - `kotoba-tech/kotoba-whisper-v2.0-faster` selecionado por padrão para Japonês.
  - `large-v3-turbo` por padrão para Chinês, Coreano e Inglês, com opção `large-v3`.
  - Detecta GPU NVIDIA (CUDA `int8_float32` / `float16`) automaticamente e cai para CPU (`int8`) se não houver GPU disponível.
- **Separação vocal (opcional):** checkbox na interface para rodar Demucs (`htdemucs`) quando há trilha sonora ou música muito alta sobre a voz.
- **Segmentação de legendas:**
  - Japonês usa MeCab (`fugashi` + `unidic-lite`) para não quebrar palavras ao meio nem iniciar linha com pontuação.
  - Remove alucinações clássicas do Whisper, loops repetitivos, suspiros isolados de baixa confiança e ecos duplicados consecutivos.
  - Ajusta sobreposições, durações mínimas/máximas e espaçamento entre blocos.
- **Retomada automática:** gera um fingerprint rápido do arquivo e salva checkpoints JSONL por bloco. Se fechar ou cancelar no meio, dá para retomar de onde parou.

### Tradução para PT-BR via API
- Pode rodar automaticamente ao final da transcrição ou de forma avulsa pelo botão **Traduzir SRT Existente**.
- Sempre mantém o `.srt` original intacto e salva a tradução em `<nome>.pt-BR.srt`.
- **Provedores:** Google Gemini API (AI Studio, chaves `AQ.` e `AIza`, padrão `gemini-3.5-flash-lite`), Vertex AI, OpenRouter, DeepSeek e OpenAI.
- **Recursos para arquivos longos (4h+):**
  - Envia lotes de 45 blocos em JSON com janela de contexto das falas anteriores e pausa de 2 s entre requisições.
  - Salva checkpoint JSONL a cada lote traduzido em `%LOCALAPPDATA%\CJKE_SRT_Generator\jobs\`. Se bater limite de cota (HTTP 429) ou cair a conexão, basta clicar novamente em **Traduzir SRT Existente** para continuar do lote pendente.
  - No Gemini, usa `safetySettings: BLOCK_NONE` e divide automaticamente lotes bloqueados por `SAFETY` ao meio para não desperdiçar cota.
  - Quebra automaticamente legendas longas em PT-BR em até 2 linhas (máx. ~42 caracteres por linha) e sinaliza pausas longas (>= 1,5 s) para evitar vírgulas juntando falantes diferentes.

## Requisitos

- Python 3.10+ (testado até 3.13)
- `ffmpeg` e `ffprobe` no `PATH` do sistema
- GPU NVIDIA com CUDA (opcional, mas recomendada)

## Como instalar e rodar

```bash
git clone https://github.com/carlosjrgit/CJKE_SRT_Generator.git
cd CJKE_SRT_Generator
```

Criar e ativar o ambiente virtual:

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

Instalar dependências:

```bash
pip install -r requirements.txt
```

Se quiser deixar a chave da API pré-preenchida (opcional), copie `.env.example` para `.env`:

```ini
TRANSLATION_PROVIDER=gemini
TRANSLATION_MODEL=gemini-3.5-flash-lite
TRANSLATION_API_KEY=sua_chave_aqui
```

Executar o programa:

```powershell
# Windows
.\.venv\Scripts\python.exe main.py
# ou dê duplo clique em executar.bat
```

```bash
# Linux / macOS
python main.py
```

## Testes

```bash
pytest tests/ -v
```

## Gerar executável no Windows

```powershell
pip install pyinstaller pillow
pyinstaller CJKE_SRT_Generator.spec --noconfirm --clean
```

O binário sai em `dist/CJKE_SRT_Generator-v2.2.0-Windows-x64.exe` (ainda depende de `ffmpeg` e `ffprobe` no `PATH`).

## Estrutura de pastas

```
CJKE_SRT_Generator/
├── core/                  # Configuração, detecção de hardware, erros e logs
├── media/                 # FFprobe, extração de áudio em streaming e Demucs opcional
├── transcription/         # Silero VAD v6, engine faster-whisper, chunks e filtros
├── japanese/              # Morfologia MeCab (fugashi) e perfil de vocabulário/dialetos JA
├── subtitles/             # Modelos SRT, segmentação, deduplicação, timing e escrita atômica
├── translation/           # Tradutor SRT via API com checkpoint e validação
├── persistence/           # Fingerprint de mídia e checkpoints JSONL
├── ui/                    # Interface PySide6, tema, widgets e workers (QThread)
├── docs/screenshots/      # Prints da interface
├── tests/                 # Suíte de testes (pytest)
├── main.py                # Ponto de entrada
├── executar.bat           # Atalho de execução no Windows
├── CJKE_SRT_Generator.spec
├── .env.example
└── requirements.txt
```

## Autor

**CJRDOOM** — © 2026 Carlos Junior
