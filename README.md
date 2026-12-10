# Machine Learning — Estudos de IA e Redes Neurais

Repositório dedicado aos estudos de Inteligência Artificial e Redes Neurais, começando pela série do **3Blue1Brown** (*Deep Learning / Neural Networks*).

## Primeiro Projeto: Reconhecimento de Dígitos Manuscritos (MNIST)

Inspirado no exemplo clássico da série do 3Blue1Brown:

- **Dataset:** [MNIST](http://yann.lecun.com/exdb/mnist/) — 70.000 imagens em escala de cinza de dígitos manuscritos (`0` a `9`), cada uma em uma grade de **28×28 pixels** (784 valores de entrada).
- **Arquitetura da rede (3b1b):**
  - **Camada de entrada:** `784` neurônios (um por pixel da imagem 28×28)
  - **Camada oculta 1:** `16` neurônios
  - **Camada oculta 2:** `16` neurônios
  - **Camada de saída:** `10` neurônios (um para cada dígito de `0` a `9`)

## Roteiro de Estudos

1. **Explorar o dataset MNIST** — baixar, carregar e visualizar imagens 28×28.
2. **Forward propagation** — pesos, vieses (*biases*) e função de ativação (sigmoide / ReLU).
3. **Função de custo (*Cost Function*)** — medir o quão longe a rede está da resposta certa.
4. **Gradiente Descendente e Backpropagation** — ajustar os pesos e vieses automaticamente.
5. **Treinar e testar a rede** — avaliar a acurácia em imagens que a rede nunca viu.

## Como Executar o Laboratório Interativo (Armilar ML Lab)

```bash
python server.py
```

Depois abra no navegador:
- **Hub principal:** `http://127.0.0.1:8000/index.html`
- **Estúdio MNIST (3b1b):** `http://127.0.0.1:8000/01-mnist-3b1b/index.html`

No estúdio você pode:
- Alterar a arquitetura da rede livremente (ex: `784 → 16 → 16 → 10`, `784 → 24 → 18 → 10`, etc.)
- Baixar automaticamente o dataset público MNIST (70.000 imagens 28×28) e treinar de verdade em NumPy
- Resetar e rodar tudo de novo com 1 clique
- Executar a rodada de teste oficial nas 10.000 imagens de teste
- Desenhar seus próprios dígitos na tela e ver os neurônios ativando em tempo real

## Estrutura do Projeto

```text
machine-learning/
├── index.html            # Hub Armilar ML Lab (aponta para todos os projetos)
├── server.py             # Servidor local + API Python/NumPy para treino e inferência
├── assets/
│   └── armilar.css       # Design system inspirado no Armilar (Life OS)
├── 01-mnist-3b1b/
│   ├── index.html        # Estúdio interativo da rede neural MNIST 28×28
│   └── mnist_net.py      # Rede neural do zero em NumPy + download/loader do MNIST
├── README.md
├── .gitignore
└── requirements.txt
```
