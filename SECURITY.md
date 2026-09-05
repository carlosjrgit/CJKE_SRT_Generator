# Política de Segurança (Security Policy)

## Versões Suportadas

Atualmente, apenas as versões mais recentes da branch principal recebem atualizações ativas de segurança e correções de vulnerabilidades.

| Versão | Suportada          |
| ------- | ------------------ |
| 1.0.x   | :white_check_mark: |
| < 1.0   | :x:                |

## Reportando uma Vulnerabilidade

A segurança dos usuários e a proteção de dados são prioridades absolutas no desenvolvimento do **CJKE_SRT_Generator**.

Se você identificou uma vulnerabilidade de segurança, falha de isolamento de processo, risco de injeção ou exposição acidental:

1. **NÃO crie uma issue pública** no GitHub detalhando a vulnerabilidade ou fornecendo código de exploração (exploit).
2. Utilize o recurso oficial do GitHub: **[GitHub Private Vulnerability Reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-communicating/privately-reporting-a-security-vulnerability)** diretamente no repositório.
3. Se o Private Vulnerability Reporting não estiver habilitado, entre em contato de forma privada com o mantenedor antes de qualquer divulgação pública.

### O que incluir no seu relatório:
* Descrição clara da vulnerabilidade e seu impacto teórico/prático.
* Passos detalhados para reprodução do problema em ambiente controlado.
* Prova de conceito (PoC) mínima e segura, **sem uso de dados reais de terceiros ou credenciais privadas**.
* Versão do software e sistema operacional onde a falha foi observada.

### Práticas de Segurança Implementadas:
* **Execução Segura de Processos:** Subprocessos externos (FFmpeg e FFprobe) nunca são executados com `shell=True` nem através de interpolação de strings.
* **Isolamento de Diretórios do Usuário:** Checkpoints e logs são salvos em diretórios seguros do usuário (`%LOCALAPPDATA%` no Windows ou `~/.config` no Linux) e nunca dentro de diretórios compartilhados arbitrários.
* **Streaming em Memória:** Não há geração de arquivos intermediários `.wav` não protegidos no disco rígido.
* **Proteção contra Injeção de Path:** Todos os caminhos de arquivos fornecidos pelo usuário são validados e canonicamente resolvidos (`Path.resolve()`).
