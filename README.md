# CJKE_SRT_Generator

[![CI Test Suite](https://github.com/carlosjrgit/CJKE_SRT_Generator/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosjrgit/CJKE_SRT_Generator/actions)
![Version](https://img.shields.io/badge/version-1.0.0-orange)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-Proprietary-lightgrey)

Aplicativo desktop completo em Python (**PySide6**) para geração automática de legendas sincronizadas no formato `.srt` a partir de vídeos e áudios, com design minimalista/técnico (**Flat Design System**) e suporte nativo especializado para **Japonês (JA)**, **Chinês (ZH)**, **Coreano (KO)** e **Inglês (EN)**.

Projetado para processar desde pequenos clipes até produções completas e arquivos massivos de centenas de gigabytes ou até **1 TB** sem esgotar a memória RAM.

---

## 📸 Interface do Programa (Screenshots)

### 1. Transcrição Ativa e Processamento com Aceleração CUDA
Interface de alta precisão com streaming por chunks, seleção dinâmica de faixas de áudio, monitoramento de progresso em tempo real e diagnóstico de hardware:
![Transcrição Ativa](docs/screenshots/transcription_active.png)

### 2. Tela Inicial — Seleção de Arquivo e Predefinições de Idioma
Área de *Drag & Drop*, suporte a múltiplos containers (`.mkv`, `.mp4`, `.avi`, `.mov`, `.webm`), seleção de modelos do Whisper (de *Tiny* a *Large-v3*) e parâmetros CJK:
![Aba de Transcrição](docs/screenshots/transcription_tab.png)

### 3. Aba Sobre — Identidade Visual, Versão e Diagnóstico de GPU
Design System Dark/Flat com a logo oficial **CJR DOOM** em moldura de alto contraste, metadados do software e status de aceleração NVIDIA CUDA:
![Aba Sobre](docs/screenshots/about_tab.png)

---

## 🎯 Proposta do Software: Uma Ferramenta de Apoio a Tradutores e Revisores

> ### 💡 Filosofia e Realismo de Uso
> 
> Em arquivos audiovisuais do mundo real, a captura de áudio raramente é impecável. Tradutores e legendadores lidam rotineiramente com cenários acusticamente desafiadores:
> * **Falas em volume baixo, murmúrios ou sussurros distantes do microfone;**
> * **Trilhas sonoras intensas, ruídos ambientes, reverberação e efeitos sonoros sobrepostos;**
> * **Falas simultâneas de múltiplos interlocutores interrompendo-se mutuamente;**
> * **Sotaques carregados, dialetos regionais, gírias rápidas ou respirações fragmentadas.**
> 
> Por essas razões inerentes à acústica e ao processamento de linguagem natural, **a proposta do CJKE_SRT_Generator NÃO é prometer uma legenda *ipsis litteris* 100% perfeita de forma mágica ou dispensar o fator humano**.
> 
> Em vez disso, o objetivo principal deste software é atuar como um **potente acelerador de produtividade**:
> 1. **Economia de Horas de Marcação Temporal:** O software automatiza a tarefa mais demorada e desgastante do processo de legendagem, que é encontrar os pontos exatos de início e fim (*timestamps*) de cada fala com precisão de milissegundos.
> 2. **Segmentação e Quebra Estruturada:** O programa entrega os blocos de texto já segmentados dentro dos limites ergonômicos de leitura (CPL e CPS), com quebras sintáticas naturais adaptadas para cada idioma (como partículas e pontuação CJK).
> 3. **Base Confiável para Ajustes Humanos:** Tradutores e revisores recebem uma minuta estruturada e sincronizada, podendo concentrar sua atenção e expertise no que a IA não faz: o refino gramatical fino, adaptação de termos culturais, correção de nomes próprios específicos e polimento estilístico.

---

## 🌟 Principais Recursos

* **Suporte a Vídeos Gigantes (Até 1 TB):**
  * Decodificação de áudio sob demanda por blocos efêmeros em memória RAM via FFmpeg.
  * Nunca gera arquivos intermediários `.wav` não protegidos no disco rígido.
* **Segmentação Especializada Multilíngue (CJKE):**
  * **Japonês (`ja`):** Análise morfológica profunda via MeCab (`fugashi` + `unidic-lite`), preservando dialetos (Kansai-ben), partículas conectivas e onomatopeias sem cortes artificiais.
  * **Chinês (`zh`):** Tratamento nativo para caracteres Hanzi sem injeção de espaços artificiais e corte balanceado por pontuação CJK.
  * **Coreano (`ko`) e Inglês (`en`):** Quebra balanceada em limites de palavras e sintaxe (*eojol*), respeitando pontuação e limites de até 40 CPL.
* **Resiliência e Recuperação de Falhas:**
  * **Fast Fingerprint:** Identificador criptográfico instantâneo (< 50ms) baseado em metadados, cabeçalho e rodapé do vídeo.
  * **Checkpoints JSONL:** Salvamento transacional bloco a bloco. Se o computador for desligado, o progresso anterior é recuperado automaticamente ao reabrir o vídeo.
* **Pipeline Adaptativo de Alta Fidelidade ASR (37 Diretrizes de Precisão):**
  * **Adaptive Audio Analysis:** Estimativa em streaming de RMS global, piso de ruído (*noise floor* - p10) e dynamic range sem carregar vídeos inteiros na RAM.
  * **Adaptive VAD & SpeechGate Classificador:** Calibração dinâmica de limiares do VAD Silero (0.25 a 0.55). Eliminação de guilhotinas com limiares absolutos fixos de RMS. Classificação em `SPEECH`, `UNCERTAIN` e `NON_SPEECH`, exigindo evidência estatística forte combinada para descarte.
  * **First Pass (Recall):** Primeira passagem orientada a recall máximo, capturando falas sutis, sussurros e respostas ultracurtas (`うん`, `え？`, `はい`, `何？`, `そう`, `マジ？`, `ほんま？`).
  * **Coverage Map & Missing Speech Recovery Pass:** Mapeamento de lacunas temporais (*gaps*) não transcritas com energia acima do piso de ruído. Retranscrição cirúrgica com `vad_filter=False` e padding acústico contextual (350ms) para recuperar falas que o VAD cortou.
  * **Retry Pass Seletivo:** Segunda passagem com beam search ampliado e `vad_filter=False` em janelas suspeitas recortadas para evitar repetir o mesmo erro de corte.
  * **Candidate Selection:** Comparação multi-hipótese (1ª passagem, Retry, Recovery) dando 70% de peso à evidência acústica, impedindo invenções sem respaldo fonético.
  * **Preservação de Dialetos e Kansai-ben:** Preservação estrita de expressões (`ほんま`, `やん`, `へん`, `せやな`, `あかん`, `めっちゃ`), onomatopeias e partículas sem conversão forçada para japonês formal de Tóquio.
  * **Prompt Inicial Neutro:** Substituição de prompts engessados com nomes fictícios por orientação neutra de fala natural e pontuação adequada.
  * **Garantia de reviewed_text no SRT:** Mapeamento não-destrutivo de metadados (`dataclasses.replace`) e garantia de que `seg.final_text` seja a fonte textual final em todos os blocos de legenda do SRT.
* **Aceleração por Hardware:**
  * Detecção automática de GPU NVIDIA (CUDA) com precisão otimizada (`float16` ou `int8_float32`).
  * Fallback automático e transparente para CPU (`int8`) sem travar a aplicação.
* **Design System Flat, Dark e Técnico:**
  * Paleta oficial: Fundo `#2E2D2D`, Superfície `#363535`, Destaque Accent `#FFAC2B`, Texto `#F0F0F0`.
  * Sem gradientes, sem glassmorphism, sem bordas circulares excessivas (raio padrão de 4px).
  * Aba **Sobre** com a logo oficial da marca **CJR DOOM** em moldura de alto contraste.

---

## 💾 Download do Executável Windows (Releases)

Caso não queira compilar ou configurar o ambiente Python manualmente, baixe a versão compilada pronta para uso:
1. Acesse [GitHub Releases](https://github.com/carlosjrgit/CJKE_SRT_Generator/releases).
2. Baixe o executável `CJKE_SRT_Generator-v1.0.0-Windows-x64.exe`.
3. (Opcional) Verifique a integridade conferindo o arquivo `SHA256SUMS.txt`.
4. Execute o aplicativo diretamente no Windows (requer FFmpeg e FFprobe instalados no sistema).

---

## 🚀 Instalação e Execução a partir do Código-Fonte

### Pré-requisitos
1. **Python 3.10 ou superior** instalado.
2. **FFmpeg e FFprobe** instalados e acessíveis no `PATH` do sistema.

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

4. **Executar a aplicação:**
   ```bash
   python main.py
   ```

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
├── docs/
│   └── screenshots/          # Imagens da interface gráfica para documentação
├── tests/                    # Suíte completa de testes automatizados com pytest
├── main.py                   # Ponto de entrada do aplicativo desktop
├── requirements.txt          # Dependências do projeto
├── SECURITY.md               # Política de segurança e reporte de vulnerabilidades
└── CONTRIBUTING.md           # Guia de desenvolvimento e contribuição
```

---

## 👤 Autoria

**Designed and developed by CJRDOOM**  
© 2026 Carlos Junior
