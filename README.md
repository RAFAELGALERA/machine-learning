# Armilar ML Lab — Estudos de IA e Redes Neurais

Laboratório interativo para estudos práticos de **Inteligência Artificial e Redes Neurais**, inspirado na série do **3Blue1Brown** (*Deep Learning / Neural Networks*) e com interface inspirada no design do **Armilar (Life OS)**.

Tudo roda **de verdade em Python + NumPy do zero** (sem frameworks pesados), controlado diretamente pelo navegador.

---

## Projeto 01 — Reconhecimento de Dígitos MNIST (28×28)

Localizado em [`01-mnist-3b1b/`](01-mnist-3b1b/), implementa uma rede neural MLP configurável sobre o dataset público **MNIST** (60.000 imagens de treino + 10.000 imagens de teste em escala de cinza `28×28`).

### O que você pode fazer no Estúdio Interativo
- **Arquitetura editável ao vivo:** comece na clássica do 3b1b (`784 → 16 → 16 → 10`) ou altere livremente camadas e neurônios (ex: `24, 18`, `64, 32`, `128, 64, 32`), além de escolher **Épocas**, **Learning Rate**, **Batch Size** e **Ativação (`ReLU` ou `Sigmoid`)**.
- **Detector de "Não é um número" (`∅` / OOD):**
  - **11º neurônio de saída (`∅`)** opcional, treinado junto com 8.000 exemplos sintéticos de não-dígitos (rabiscos, formas geométricas, ruído, grades, carinhas e patches embaralhados do MNIST).
  - **Limiar de confiança mínima** ajustável por slider + leitura de **Incerteza (Entropia normalizada)**.
- **Canvas de desenho 28×28:** desenhe dígitos (ou rabiscos!) na tela, veja a entrada exata 28×28 com auto-centralização estilo MNIST, as probabilidades de `0–9` (+ `∅`) e os neurônios acendendo em tempo real na topologia.
- **Treino, Reset e Teste Oficial:** acompanhe a curva de **Acurácia & Loss** por época, clique em **Rodar Tudo de Novo** com 1 clique e execute a avaliação oficial nas **10.000 imagens de teste** (+ taxa de rejeição de não-números).
- **✦ Códice Armilar (oculto por padrão):** guia didático em 5 abas com diagramas SVG, contas numéricas e analogias intuitivas explicando cada conceito da rede.
- **⚙ Como Fazer (oculto por padrão):** roteiro passo a passo de ferramentas, downloads, `.venv`, dataset MNIST e comandos prontos para copiar.

---

## Como Executar Localmente

### Pré-requisitos
- **Python 3.10+**
- **NumPy** (`pip install -r requirements.txt`)

### Subir o laboratório

```bash
pip install -r requirements.txt
python server.py
```

Depois abra no navegador:
- **Hub principal (Armilar ML Lab):** `http://127.0.0.1:8000/index.html`
- **Estúdio MNIST 28×28:** `http://127.0.0.1:8000/01-mnist-3b1b/index.html`

> Na primeira vez que clicar em **Treinar Rede**, o dataset público MNIST (~11 MB) é baixado automaticamente para `01-mnist-3b1b/data/` (ignorado pelo `.gitignore`).

---

## Roteiro de Estudos

- [x] **Projeto 01 — MNIST 28×28 do zero em NumPy** (Forward pass, Cross-Entropy Loss, Backpropagation, Gradiente Descendente, Topologia ao vivo, Detector `∅` de Não-Números, Códice Didático e Guia Prático)
- [ ] **Projeto 02 — Visualizador de Gradiente Descendente 2D/3D** *(em breve)*
- [ ] **Projeto 03 — Redes Convolucionais (CNN) & Filtros Visuais** *(em breve)*

---

## Estrutura do Repositório

```text
machine-learning/
├── index.html            # Hub Armilar ML Lab (catálogo interativo dos projetos)
├── server.py             # Servidor HTTP local + API Python/NumPy para treino e inferência
├── assets/
│   └── armilar.css       # Design system inspirado no Armilar (Life OS)
├── 01-mnist-3b1b/
│   ├── index.html        # Estúdio MNIST 28×28 + Códice Didático + Guia Como Fazer
│   └── mnist_net.py      # Rede neural do zero em NumPy + loader MNIST + gerador OOD (∅)
├── README.md
├── .gitignore
└── requirements.txt
```
