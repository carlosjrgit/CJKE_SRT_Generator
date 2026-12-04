# CJKE_SRT_Generator

[![CI Test Suite](https://github.com/carlosjrgit/CJKE_SRT_Generator/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosjrgit/CJKE_SRT_Generator/actions)
![Version](https://img.shields.io/badge/version-2.2.0-orange)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![Tests](https://img.shields.io/badge/tests-75%20passing-brightgreen)
![License](https://img.shields.io/badge/license-Proprietary-lightgrey)

Aplicativo desktop em Python (**PySide6**) para geração automática de legendas sincronizadas (`.srt`) e tradução blindada para **Português do Brasil (`pt-BR`)** a partir de vídeos e áudios, com design minimalista/técnico (**Flat Design System**) e especialização nativa em **Japonês (JA)**, **Chinês (ZH)**, **Coreano (KO)** e **Inglês (EN)**.

Projetado com **arquitetura limpa v2.2** em streaming de memória RAM para processar desde clipes curtos até vídeos longos de **4h+** e arquivos massivos de centenas de gigabytes (até **1 TB**) sem gerar `.wav` gigantes em disco.

---

## 📸 Interface do Programa (v2.2.0)

### 1. Tela Inicial — Seleção de Modelo ASR, Idioma e Tradução Blindada via API
Área de *Drag & Drop*, seleção automática do modelo ASR ideal por idioma (**Kotoba-Whisper v2.0** para Japonês; **Whisper Large-v3-Turbo / Large-v3** para Chinês, Coreano e Inglês), separação vocal opcional (**Demucs**), painel de tradução blindada (Google Gemini AI Studio, OpenRouter, DeepSeek, OpenAI) e botão avulso **"Traduzir SRT Existente"**:
![Aba de Transcrição](docs/screenshots/transcription_tab.png)

### 2. Transcrição Ativa com Silero VAD v6 + Aceleração NVIDIA CUDA
Processamento em streaming por chunks de 4 minutos com progresso em tempo real, velocidade (`x`), estimativa de tempo restante, controles de pausa/cancelamento e badge de hardware GPU/CPU:
![Transcrição Ativa](docs/screenshots/transcription_active.png)

### 3. Aba Sobre — Identidade Visual, Versão 2.2.0 e Especificações Técnicas
Design System Dark/Flat com a logo oficial **CJR DOOM** em moldura de alto contraste, versão atual e resumo do motor v2.2:
![Aba Sobre](docs/screenshots/about_tab.png)

---

## 🎯 Proposta do Software: Uma Ferramenta de Apoio a Tradutores e Revisores

> ### 💡 Filosofia e Realismo de Uso
>
> Em arquivos audiovisuais do mundo real, a captura de áudio raramente é impecável. Tradutores e legendadores lidam rotineiramente com cenários acusticamente desafiadores:
> * **Falas em volume baixo, cochichos ou sussurros distantes do microfone;**
> * **Trilhas sonoras intensas, ruídos ambientes, reverberação e efeitos sonoros sobrepostos;**
> * **Falas simultâneas de múltiplos interlocutores interrompendo-se mutuamente;**
> * **Sotaques carregados, dialetos regionais (como Kansai-ben), gírias rápidas ou respirações fragmentadas.**
>
> Por essas razões inerentes à acústica e ao processamento de linguagem natural, **a proposta do CJKE_SRT_Generator NÃO é prometer uma legenda *ipsis litteris* 100% perfeita de forma mágica ou dispensar o fator humano**.
>
> Em vez disso, o objetivo principal deste software é atuar como um **potente acelerador de produtividade**:
> 1. **Economia de Horas de Marcação Temporal:** O software automatiza a tarefa mais demorada e desgastante da legendagem, encontrando início e fim (*timestamps*) de cada fala com precisão de milissegundos.
> 2. **Segmentação Morfológica e Quebra Estruturada:** Entrega blocos dentro dos limites ergonômicos de leitura (CPL e CPS), sem cortar palavras japonesas ao meio e já formatando traduções `pt-BR` em até 2 linhas equilibradas (~42 CPL).
> 3. **Base Confiável para Revisão Humana:** Tradutores e revisores recebem tanto o `.srt` original quanto o `.pt-BR.srt` traduzido lado a lado, podendo concentrar seu esforço no polimento fino e estilístico.

---

## 🌟 Principais Recursos (Arquitetura v2.2)

### 🎙️ Pipeline Limpo de Áudio e Silero VAD v6 (Dupla Via)
* **Streaming de Áudio Cru (16 kHz mono):** Decodificação sob demanda via FFmpeg (`highpass=f=80`, sem `dynaudnorm` destrutivo por padrão), preservando o SNR original e a métrica real de `no_speech_prob` do modelo ASR. Suporta arquivos de até **1 TB** sem criar `.wav` intermediários em disco.
* **Silero VAD v6 Anti-Deriva LSTM + Sussurros:**
  * Reseta o estado recorrente `(h, c)` do LSTM do `silero_vad_v6.onnx` a cada **15 s** (com overlap de **5 s** e *max-pooling*), eliminando a cegueira por saturação em cenas longas com ruído contínuo.
  * **Detecção de cochichos e sussurros (`-30 dB` a `-42 dB`):** aplica ganho RMS local limitado (`alvo -24 dB`, máximo `+10 dB`, piso `-50 dB`) **exclusivamente na cópia enviada ao VAD** (`threshold = 0.22 / neg_threshold = 0.14`), enquanto o motor ASR continua recebendo o **áudio cru limpo** sem amplificar chiado de fundo.
  * **Teto de janela otimizado (`12 s` / agrupamento `11 s`):** evita truncamento, gagueira e perda de alinhamento em modelos destilados.

### 🧠 Motor ASR Multi-Modelo (`faster-whisper` / CTranslate2)
* **Seleção automática por idioma** (alterável na interface):
  * **Japonês (`ja`):** `kotoba-tech/kotoba-whisper-v2.0-faster` (especializado em japonês coloquial e dialetos, com proteção nativa contra falha de `alignment_heads` no `ctranslate2.dll`).
  * **Chinês (`zh`), Coreano (`ko`) e Inglês (`en`):** `large-v3-turbo` por padrão, com opção `large-v3` para precisão máxima.
* **Separação Vocal IA opcional (`Demucs / htdemucs`):** ativável por checkbox na UI apenas para vídeos com música/BGM muito alto cobrindo a fala.
* **Aceleração por Hardware:** detecção automática de GPU NVIDIA (CUDA `int8_float32` / `float16`) com fallback transparente para CPU (`int8`).

### ✂️ Filtros Cirúrgicos e Segmentação Especializada (CJKE)
* **Análise Morfológica Japonesa (`MeCab` via `fugashi` + `unidic-lite`):** impede cortes no meio de palavras (`紹介`, `マッサージ`) e pontuação órfã no início de linha (`?`, `。`, `、`, `っ`).
* **Preservação de Dialetos e Fala Natural:** mantém Kansai-ben, falas simultâneas sobrepostas e repetições enfáticas legítimas (`ダメダメダメ`, `待って待って`), bloqueando apenas loops degenerados reais do Whisper, alucinações clássicas de créditos/YouTube, vocalizações não-léxicas puras, suspiros isolados de baixa confiança (`ああ`/`うん` fracos) e ecos consecutivos idênticos.
* **Relatório de Diagnóstico:** gera opcionalmente `<video>_debug_report.json` com cobertura temporal e métricas acústicas por segmento.

### 🌐 Tradução SRT Blindada via API (Integrada + Avulsa)
* **Dois modos de uso** (sempre preservando o `.srt` original intacto e gravando `<nome>.pt-BR.srt` ao lado):
  1. **Integrada à transcrição:** marque *"Traduzir para PT-BR via API (Blindada)"* antes de gerar.
  2. **Botão "Traduzir SRT Existente":** traduza qualquer `.srt` já existente sem precisar transcrever o vídeo novamente.
* **Provedores suportados:**
  * **Google Gemini API (AI Studio — padrão `gemini-3.5-flash-lite`):** detecção automática de chaves `AQ.` e `AIza`, com `safetySettings: BLOCK_NONE` nas 4 categorias e *fail-fast* em erros `400/401/403/404`.
  * **Google Vertex AI**, **OpenRouter**, **DeepSeek API** e **OpenAI / endpoints compatíveis**.
* **Proteções para Vídeos Longos (4h+):**
  * **Checkpoint retomável por lote (JSONL):** salva cada lote concluído em `%LOCALAPPDATA%\CJKE_SRT_Generator\jobs\translation_*.jsonl`. Se atingir limite de cota (`HTTP 429`), cair a conexão ou cancelar, basta clicar novamente em *"Traduzir SRT Existente"* para retomar do ponto exato onde parou.
  * **Economia de cota + anti-RPM:** lotes JSON estruturados de **45 blocos** com janela de contexto, pausa preventiva de **2 s** entre lotes e backoff progressivo em `HTTP 429` (`6s, 15s, 35s, 60s` respeitando `Retry-After`).
  * **Bisseção inteligente em bloqueios `SAFETY`:** divide o lote ao meio recursivamente (até sublote mínimo de 4 blocos) para traduzir as partes limpas sem queimar cota em retries individuais.
  * **Qualidade de legenda profissional (`TranslationGuard`):** bloqueia alucinações de roteiro, respostas meta e vazamento de caracteres CJK; aplica **quebra balanceada automática em até 2 linhas (~42 CPL)** sem preposições soltas e envia marcação de **pausas longas (`≥ 1,5 s`)** para evitar vírgulas conectando falantes diferentes.

### 🛡️ Resiliência e Design System
* **Fast Fingerprint + Checkpoints JSONL de Transcrição:** se a transcrição for interrompida ou pausada, o progresso salvo por chunk é retomado automaticamente ao reabrir o vídeo.
* **Design System Flat, Dark e Técnico:** paleta `#2E2D2D` / `#363535` / `#FFAC2B` / `#F0F0F0`, sem gradientes ou sombras excessivas, com aba **Sobre** exibindo a marca **CJR DOOM**.

---

## 🚀 Instalação e Execução a partir do Código-Fonte

### Pré-requisitos
1. **Python 3.10 ou superior** (testado em 3.10 – 3.13).
2. **FFmpeg e FFprobe** instalados e acessíveis no `PATH` do sistema.
3. *(Opcional)* GPU NVIDIA com suporte CUDA para aceleração.

### Passo a Passo

1. **Clonar o repositório:**
   ```bash
   git clone https://github.com/carlosjrgit/CJKE_SRT_Generator.git
   cd CJKE_SRT_Generator
   ```

2. **Criar e ativar o ambiente virtual:**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. *(Opcional)* **Configurar tradução via `.env`:**
   Copie `.env.example` para `.env` (nunca versionado pelo Git) e preencha sua chave de API — ou informe diretamente na interface do aplicativo:
   ```ini
   TRANSLATION_PROVIDER=gemini
   TRANSLATION_MODEL=gemini-3.5-flash-lite
   TRANSLATION_API_KEY=sua_chave_aqui
   ```

5. **Executar a aplicação:**
   * **Windows (atalho rápido):** dê duplo clique em `executar.bat`, ou rode:
     ```powershell
     .\.venv\Scripts\python.exe main.py
     ```
   * **Linux / macOS:**
     ```bash
     python main.py
     ```

---

## 🧪 Executando os Testes Automatizados

O projeto conta com **75 testes automatizados** (`pytest`) cobrindo pipeline v2.2, Silero VAD anti-deriva/sussurros, filtros linguísticos, segmentação MeCab, checkpoints, tradutor API blindado e interface PySide6:

```bash
pytest tests/ -v
```

---

## 📦 Compilação do Executável Windows (`.exe`)

Para gerar o executável autônomo para Windows a partir do código-fonte:

```powershell
pip install pyinstaller pillow
pyinstaller CJKE_SRT_Generator.spec --noconfirm --clean
```

O executável compilado será gerado em `dist/CJKE_SRT_Generator-v2.2.0-Windows-x64.exe` (requer FFmpeg e FFprobe no `PATH`).

---

## 📂 Estrutura do Projeto

```
CJKE_SRT_Generator/
├── core/
│   ├── config.py                    # Configurações globais v2.2, presets CJKE, VAD e provedores API
│   ├── hardware.py                  # Detecção de GPU/CUDA, VRAM e CPU threads
│   ├── errors.py                    # Hierarquia de exceções customizadas
│   └── logging_setup.py             # Logger rotativo e repassador de logs para a UI
├── media/
│   ├── probe.py                     # Análise de metadados e faixas de áudio via FFprobe
│   ├── audio_extractor.py           # Extração de áudio cru em streaming via FFmpeg (16 kHz mono)
│   └── vocal_separator.py           # Separação vocal IA opcional via Demucs (htdemucs)
├── transcription/
│   ├── vad_segmenter.py             # Silero VAD v6 (ONNX) anti-deriva LSTM 15s/5s + ganho de sussurros
│   ├── engine.py                    # Motor ASR (Kotoba-Whisper v2.0 / Whisper Large-v3 / Turbo)
│   ├── chunker.py                   # Orquestrador de chunks de 4 min com offsets absolutos
│   ├── confidence.py                # Analisador de confiança multi-métrica calibrado para CJK
│   ├── hallucination_detector.py    # Filtro de alucinações clássicas por idioma (JA, ZH, KO, EN)
│   ├── repetition_detector.py       # Detector de loops degenerados preservando ênfase legítima
│   └── microsegment_validator.py    # Validação física de microsegmentos e filtro de suspiros fracos
├── japanese/
│   ├── morphology.py                # Analisador morfológico MeCab (fugashi + unidic-lite)
│   └── jav_profile.py               # Léxico coloquial/dialetal, contrações e filtros não-léxicos JA
├── subtitles/
│   ├── models.py                    # Dataclasses WordTiming, TranscriptionSegment e SubtitleBlock
│   ├── segmenter.py                 # Quebra ergonômica de legendas com fronteiras MeCab (JA/ZH/KO/EN)
│   ├── deduplicator.py              # Deduplicação temporal de overlaps e ecos consecutivos
│   ├── overlap_resolver.py          # Resolução de sobreposições preservando diálogos simultâneos
│   ├── timing_fixer.py              # Normalização de durações e gaps mínimos (padrão Subtitle Edit)
│   ├── srt_writer.py                # Escrita atômica UTF-8 de arquivos .srt
│   └── validators.py                # Validador de integridade estrutural do SRT
├── translation/
│   └── api_translator.py            # Tradutor SRT blindado (Gemini/OpenRouter/DeepSeek/OpenAI),
│                                    # checkpoint JSONL, bisseção SAFETY, wrap 2 linhas e pausas
├── persistence/
│   ├── fingerprint.py               # Identificador criptográfico rápido para vídeos gigantes
│   └── checkpoint_mgr.py            # Checkpoint transacional JSONL com retomada automática
├── ui/
│   ├── assets/                      # Logo oficial CJR DOOM (.jpg / .ico)
│   ├── main_window.py               # Janela principal PySide6 (abas Transcrição e Sobre)
│   ├── worker.py                    # QThreads desacoplados (TranscriptionWorker e SRTTranslationWorker)
│   ├── theme.py                     # Design System Flat, Dark e Técnico
│   └── widgets/                     # AudioTrackSelector, ProgressCard e LogViewerDialog
├── docs/
│   └── screenshots/                 # Capturas reais da interface v2.2.0
├── tests/                           # Suíte de 75 testes automatizados (pytest)
├── main.py                          # Ponto de entrada do aplicativo desktop
├── executar.bat                     # Atalho de execução direta no Windows
├── CJKE_SRT_Generator.spec          # Configuração PyInstaller para build Windows x64
├── .env.example                     # Modelo de variáveis de ambiente para tradução API
├── requirements.txt                 # Dependências Python do projeto
├── SECURITY.md                      # Política de segurança
└── CONTRIBUTING.md                  # Guia de contribuição
```

---

## 👤 Autoria

**Designed and developed by CJRDOOM**  
© 2026 Carlos Junior
