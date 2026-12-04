# Guia de Contribuição (Contributing Guide)

Obrigado pelo interesse em contribuir com o **CJKE_SRT_Generator**!

Este projeto segue diretrizes rigorosas de engenharia segura (SSDLC) e design system consistente (Flat, Dark, Minimal e Técnico).

---

## 🚀 Ambiente de Desenvolvimento Local

### Pré-requisitos
1. **Python 3.10 ou superior** (Recomendado 3.11 ou 3.12/3.13).
2. **FFmpeg e FFprobe** instalados e acessíveis na variável de ambiente `PATH`.
3. *(Opcional)* Placa de vídeo NVIDIA com drivers atualizados para aceleração via CUDA.

### Passo a Passo de Instalação

1. Clone o repositório:
   ```bash
   git clone https://github.com/carlosjrgit/CJKE_SRT_Generator.git
   cd CJKE_SRT_Generator
   ```

2. Crie e ative o ambiente virtual isolado:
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

3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

4. Execute a aplicação:
   ```bash
   python main.py
   ```

---

## 🧪 Executando os Testes Automatizados

Todo novo recurso ou correção de bug **deve** ser acompanhado de testes unitários ou de integração:

```bash
pytest tests/ -v
```

Certifique-se de que 100% dos testes passem antes de abrir uma Pull Request.

---

## 🎨 Diretrizes do Design System

Ao criar ou modificar componentes de interface:
* **Estética:** Dark, Minimal, Flat, Geometric e Technical.
* **Proibido:** Gradientes, glassmorphism, excesso de sombras, bordas excessivamente arredondadas (o border-radius padrão é estritamente **4px**, e **2px** para barras/badges).
* **Cores Oficiais:**
  * Background: `#2E2D2D`
  * Surface: `#363535`
  * Surface Elevated: `#3D3C3C`
  * Accent / Primary: `#FFAC2B`
  * Text Primary: `#F0F0F0`
  * Text Secondary: `#BDBDBD`
* **Tipografia:** Fonte principal `Inter` (ou `Segoe UI` como fallback). Informações técnicas e logs devem utilizar `JetBrains Mono` (ou `Consolas`).

---

## 🔒 Diretrizes de Segurança para PRs

1. **Nunca envie segredos ou dados pessoais** no código, comentários ou arquivos de teste.
2. **Subprocessos Seguros:** Chamadas para executáveis externos (`ffmpeg`, `ffprobe`) devem sempre usar listas estruturadas de argumentos (`subprocess.run(["cmd", "arg1", ...])`), nunca `shell=True` ou interpolação com `f-strings`.
3. **Validação de Caminhos:** Sempre resolva caminhos com `Path.resolve()` e valide sua existência.
4. **Sem Arquivos Gigantes:** Nunca faça commit de arquivos de vídeo/áudio ou datasets no repositório Git. Utilize mocks e áudios sintéticos via FFmpeg nos testes (veja `tests/test_media_integration.py` como exemplo).
