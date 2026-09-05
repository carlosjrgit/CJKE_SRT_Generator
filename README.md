# CJKE_SRT_Generator

[![CI Test Suite](https://github.com/carlosjrgit/CJKE_SRT_Generator/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosjrgit/CJKE_SRT_Generator/actions)
![Version](https://img.shields.io/badge/version-1.0.0-orange)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-Proprietary-lightgrey)

Aplicativo desktop completo em Python (**PySide6**) para geração automática de legendas `.srt` de alta fidelidade a partir de vídeos, com design minimalista/técnico (**Flat Design System**) e suporte nativo especializado para **Japonês (JA)**, **Chinês (ZH)**, **Coreano (KO)** e **Inglês (EN)**.

Projetado para suportar desde clipes curtos até arquivos massivos de centenas de GB ou até **1 TB** sem esgotar a memória RAM.

---

## 🌟 Principais Recursos

* **Suporte a Vídeos Gigantes (Até 1 TB):**
  * Decodificação de áudio sob demanda por blocos efêmeros em memória RAM via FFmpeg.
  * Nunca gera arquivos intermediários `.wav` não protegidos no disco rígido.
* **Segmentação Especializada Multilíngue (CJKE):**
  * **Japonês (`ja`) e Chinês (`zh`):** Tratamento nativo para idiomas CJK sem espaços, quebra por pontuação CJK (`。`, `、`, `！`, `？`, `…`), limites visuais de 14 a 18 CPL (*Characters Per Line*) e pausas de fala.
  * **Inglês (`en`) e Coreano (`ko`):** Quebra balanceada em limites de palavras e sintaxe (*eojol*), respeitando pontuação e limites de até 40 CPL.
* **Resiliência e Recuperação de Falhas:**
  * **Fast Fingerprint:** Identificador criptográfico instantâneo (< 50ms) baseado em metadados, cabeçalho e rodapé do vídeo.
  * **Checkpoints JSONL:** Salvamento transacional bloco a bloco. Se o computador for desligado, o progresso anterior é recuperado automaticamente ao reabrir o vídeo.
* **Pipeline Anti-Alucinação Multicamadas:**
  * Silero VAD integrado com speech padding.
  * SpeechGate: Portão de energia acústica RMS e descarte de ruídos vocais não-léxicos.
  * MicroSegmentValidator: Validação física de taxa máxima de caracteres por segundo.
  * ConfidenceAnalyzer: Score multi-métrica (logprob, no_speech, word probabilities).
  * RetryDecoder: Segunda passagem acústica seletiva para trechos com confiança intermediária.
  * HallucinationDetector: Listas negras de créditos/alucinações típicas por idioma (JA, EN, ZH, KO).
* **Aceleração por Hardware:**
  * Detecção automática de GPU NVIDIA (CUDA) com precisão otimizada (`int8_float32` para arquiteturas Pascal, `float16` para Turing/Ampere/Ada).
  * Fallback automático e transparente para CPU (`int8`) sem travar a aplicação.
* **Design System Flat, Dark e Técnico:**
  * Paleta oficial: Fundo `#2E2D2D`, Superfície `#363535`, Destaque Accent `#FFAC2B`, Texto `#F0F0F0`.
  * Sem gradientes, sem glassmorphism, sem bordas circulares excessivas (raio padrão de 4px).
  * Aba **Sobre** dedicada com apresentação da logo oficial em moldura de alto contraste.

---

## 📂 Estrutura do Projeto

```
CJKE_SRT_Generator/
├── core/
│   ├── config.py             # Configurações globais e presets por idioma
│   ├── hardware.py           # Detecção de GPU/CUDA, VRAM e CPU threads
│   ├── errors.py             # Hierarquia de exceções customizadas
│   └── logging_setup.py      # Logger rotativo e repassador de logs para UI
├── media/
│   ├── probe.py              # Análise de metadados e faixas via FFprobe
│   └── audio_extractor.py    # Extração de áudio streaming via FFmpeg
├── transcription/
│   ├── engine.py             # Wrapper faster-whisper com VAD e word timestamps
│   ├── chunker.py            # Orquestrador de janelas de processamento e offsets
│   ├── confidence.py         # Analisador de confiança acústica e multi-métrica
│   ├── hallucination_detector.py # Filtro de alucinações por idioma (JA, EN, ZH, KO)
│   ├── repetition_detector.py    # Detecção de loops e degeneração do Whisper
│   ├── microsegment_validator.py # Validação física de taxa de caracteres
│   ├── retry_decoder.py      # Decodificador de 2ª passagem para trechos suspeitos
│   └── speech_gate.py        # Portão de fala linguística vs vocalizações
├── subtitles/
│   ├── models.py             # Dataclasses de WordTiming, Segment e SubtitleBlock
│   ├── segmenter.py          # Motor de quebra de legendas específico para JA/ZH/KO/EN
│   ├── deduplicator.py       # Deduplicação temporal e fonética entre chunks
│   ├── overlap_resolver.py   # Resolução de sobreposições de borda
│   ├── timing_fixer.py       # Normalização de durações e gaps mínimos
│   ├── srt_writer.py         # Formatação SRT, validação e escrita atômica
│   └── validators.py         # Validador de integridade estrutural do SRT
├── persistence/
│   ├── fingerprint.py        # Identificador ultra-rápido de arquivos gigantes
│   └── checkpoint_mgr.py     # Gerenciamento de estado transacional (JSONL + resume)
├── ui/
│   ├── assets/               # Imagens e logo oficial
│   ├── main_window.py        # Janela principal com abas Transcrição e Sobre
│   ├── worker.py             # QThread desacoplado com sinais Qt
│   ├── theme.py              # Estilização Flat, Dark e Técnica oficial
│   └── widgets/              # Seletores de faixas, cards de progresso e logs
├── tests/                    # Suíte completa de testes automatizados com pytest
├── main.py                   # Ponto de entrada do aplicativo desktop
├── requirements.txt          # Dependências do projeto
├── SECURITY.md               # Política de segurança e reporte de vulnerabilidades
└── CONTRIBUTING.md           # Guia de desenvolvimento e contribuição
```

---

## 🚀 Instalação e Execução

### Pré-requisitos
1. **Python 3.10 ou superior** instalado.
2. **FFmpeg e FFprobe** instalados e acessíveis no `PATH` do sistema.

### Passo a Passo

1. **Clonar ou acessar a pasta do projeto:**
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

4. **Executar a aplicação:**
   ```bash
   python main.py
   ```

---

## 💾 Download do Executável Windows (Releases)

Caso não queira compilar ou configurar o ambiente Python manualmente, baixe a versão compilada pronta para uso:
1. Acesse [GitHub Releases](https://github.com/carlosjrgit/CJKE_SRT_Generator/releases).
2. Baixe o executável `CJKE_SRT_Generator-v1.0.0-Windows-x64.exe`.
3. (Opcional) Verifique a integridade conferindo o arquivo `SHA256SUMS.txt`.
4. Execute o aplicativo diretamente no Windows (requer FFmpeg instalado no sistema).

---

## 🧪 Executando os Testes Automatizados

O projeto conta com suíte abrangente de testes unitários e de integração:

```bash
pytest tests/ -v
```

---

## 📦 Compilação do Executável (.exe)

Para gerar o executável autônomo para Windows a partir do código-fonte:

```powershell
pip install pyinstaller pillow
pyinstaller CJKE_SRT_Generator.spec --noconfirm --clean
```

O executável compilado estará localizado em `dist/CJKE_SRT_Generator-v1.0.0-Windows-x64.exe`.

---

## 👤 Autoria

**Designed and developed by CJRDOOM**  
© 2026 Carlos Junior
