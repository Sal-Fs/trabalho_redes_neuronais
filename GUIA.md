# Guia da fase das arquiteturas

## Objetivo desta fase

Cada membro implementa e treina a sua arquitetura sobre os mesmos dados e com o mesmo treino que os outros. No fim, o grupo tem uma tabela que compara as arquiteturas de forma justa: erro de previsão, número de parâmetros, tempo de treino e tempo de inferência.

O modelo prevê a velocidade e a aceleração dos 10 s seguintes a partir dos 60 s anteriores, sem saber onde está o veículo. Mais tarde, o erro do modelo em cada troço de estrada dá o índice de criticidade. Por isso interessa um modelo que preveja bem a condução normal.

| Membro | Arquitetura | Ficheiro | Classe |
| --- | --- | --- | --- |
| A | MLP | `models/mlp.py` | `MLP` |
| B | 1D-CNN | `models/cnn.py` | `CNN1D` |
| C | LSTM e GRU | `models/rnn.py` | `LSTM` e `GRU` |
| D | Transformer pequeno, até ~100 mil parâmetros | `models/transformer.py` | `Transformer` |

### Prazos

- Sexta, 20 nov: o modelo corre e memoriza um batch.
- Segunda, 23 nov: primeira corrida com a configuração base.
- Quinta, 26 nov: afinação feita e resultados finais com 5 seeds.
- Sexta, 27 nov: tabela comparativa fechada. Depois desta data não há experiências novas.

## Preparar o computador

Fazes isto uma vez.

1. Clona o repositório e instala as dependências.

   ```bash
   git clone https://github.com/Sal-Fs/trabalho_redes_neuronais.git
   ```

   ```bash
   pip install -r requirements.txt
   ```

2. Copia os `telemetry_*.csv` para uma pasta tua, fora do repositório. Os dados nunca vão para o git.

3. Gera os dados processados e confirma que são iguais aos do grupo.

   ```bash
   python preprocess.py --raw "<pasta com os CSV>" --out data/processed/v1
   ```

   ```bash
   python freeze.py
   ```

   Tens de ver `data match frozen v1`. Se não vires, não treines e avisa o grupo.

## O que o modelo recebe e devolve

O pré-processamento já faz tudo o que é preciso antes do modelo: limpa os dados, reamostra a 1 Hz, corta as janelas, divide por viagem e normaliza. Não precisas de mexer em dados.

- **Entrada `x`**, com forma `[batch, 60, 8]`. São 60 segundos com 8 valores por segundo: velocidade, aceleração, taxa de viragem, os três eixos do acelerómetro, uma marca a dizer se esse segundo é uma observação real do GPS e os segundos desde a última observação real.
- **Saída**, com forma `[batch, 10, 2]`. São 10 segundos com 2 valores: velocidade e aceleração.

Tudo vem normalizado. O `train.py` e o `evaluate.py` tratam de voltar a km/h e m/s2.

## Os teus passos

### 1. Escreve a classe do modelo

O construtor recebe sempre `n_features`, `t_in`, `t_out` e `n_targets`. Os teus hiperparâmetros vêm a seguir, com valores por omissão. Vê `models/linear.py`, que é o exemplo mais pequeno que funciona.

```python
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_features, t_in, t_out, n_targets, hidden=128, dropout=0.1):
        super().__init__()
        self.t_out, self.n_targets = t_out, n_targets
        ...

    def forward(self, x):                       # x: [batch, t_in, n_features]
        ...
        return y.view(-1, self.t_out, self.n_targets)   # [batch, t_out, n_targets]
```

### 2. Confirma que o modelo aprende

```bash
python train.py --model mlp --overfit-batch
```

O modelo treina num só batch. A perda final tem de ficar muito abaixo da inicial. Se não descer, o problema está no modelo e não nos dados.

### 3. Faz a primeira corrida

```bash
python train.py --model mlp --tag base --seed 0
```

O treino para sozinho quando o erro na validação deixa de melhorar. O checkpoint fica em `runs/` e o resultado na validação fica em `results/train_log.csv`.

Para saber se o modelo presta, compara com as referências no fold 0:

| Referência | Erro médio da velocidade |
| --- | --- |
| Persistência (a velocidade não muda) | 5,64 km/h |
| Modelo linear | 4,50 km/h |

### 4. Afina os hiperparâmetros

Cada configuração tem a sua `--tag`, para não escrever por cima das outras.

```bash
python train.py --model mlp --tag h256 --hparams '{"hidden": 256}'
```

Escolhe a melhor configuração pela coluna `best_val_mae_kmh` de `results/train_log.csv`. Usa no máximo 10 configurações, como os outros. Não olhes para o teste para escolher.

### 5. Corre os resultados finais

Com a configuração escolhida, treina as seeds 0 a 4 e avalia os 5 checkpoints.

```bash
python train.py --model mlp --tag h256 --hparams '{"hidden": 256}' --seed 1
```

```bash
python evaluate.py runs/mlp-h256_f0_s0.pt runs/mlp-h256_f0_s1.pt runs/mlp-h256_f0_s2.pt runs/mlp-h256_f0_s3.pt runs/mlp-h256_f0_s4.pt
```

### 6. Partilha os resultados

Faz `git pull` antes de avaliar e commit logo a seguir, para não haver conflitos nos CSV. Vão para o git o teu ficheiro em `models/`, o `results/results.csv` e o `results/train_log.csv`. Os checkpoints e os dados ficam só no teu computador.

## Regras

- Não alteres `preprocess.py`, `data.py`, `train.py` nem `evaluate.py`. Se achares que algo está mal, diz ao grupo e muda-se para todos.
- Usa sempre o fold 0 para a comparação. Os outros folds servem mais tarde para o índice de criticidade.
- A escolha de hiperparâmetros usa só a validação. O teste serve só para o número final.
- Regista o que experimentaste e porquê. Vai fazer falta para o relatório.
- Os dados e os mapas são privados. Não os mostres fora do grupo.

## Quando algo corre mal

- **A perda fica em `nan` ou dispara.** Baixa o `--lr` para `3e-4`. Se não resolver, limita os valores de entrada dentro do modelo, por exemplo com `x.clamp(-10, 10)`, e escreve no relatório que o fizeste.
- **O modelo não bate o linear.** É um resultado válido, mas tem de ser explicado no relatório. Antes disso, confirma o passo 2 e experimenta menos parâmetros, porque há poucos dados.
- **O treino é lento.** Os dados são pequenos e o CPU chega. Se uma época demorar mais de um minuto, o modelo é provavelmente grande demais.

Os detalhes técnicos estão no `README.md`.
