# Guia da fase das arquiteturas

Este guia explica, passo a passo, o que cada membro tem de fazer nesta fase. Lê-o todo uma vez antes de começar. Os detalhes técnicos estão no `README.md`, mas não precisas deles para seguir este guia.

## Resumo em 7 passos

1. Preparas o computador e geras os dados (uma vez).
2. Escreves a classe do teu modelo num ficheiro dentro de `models/`.
3. Confirmas que o modelo consegue aprender um só batch.
4. Treinas o modelo com uma configuração base.
5. Experimentas até 10 configurações e escolhes a melhor pela validação.
6. Treinas a melhor configuração nos 7 folds e vês o resumo.
7. Envias o teu código e os resultados para o GitHub.

## 1. Para que serve esta fase

### O problema

Queremos encontrar problemas na via: troços onde os condutores abrandam ou travam repetidamente sem que a infraestrutura conhecida o explique. Rotundas, semáforos, passadeiras, stops e lombas obrigam a travar, e isso é normal. Curvas perigosas, má visibilidade, cruzamentos mal desenhados ou pavimento degradado também fazem abrandar, e são esses os problemas que procuramos.

Para isso, treinamos uma rede neuronal que aprende a conduzir "normalmente". A rede vê os últimos 60 segundos de condução e prevê como vai mudar a velocidade nos 10 segundos seguintes. A rede **não sabe onde o carro está**, porque não recebe a posição nem a hora.

Quando o carro trava, a rede não consegue prever essa travagem, porque não sabe o que vem à frente. Fica um erro, que é a diferença entre o que aconteceu e o que a rede previu. Se esse erro aparece sempre no mesmo sítio, em muitas passagens, a causa está na estrada. Mais tarde, com o mapa do OpenStreetMap, desconta-se a parte do erro que as rotundas, os semáforos, as passadeiras, os stops e as lombas explicam. O que sobra é o índice de anomalia, e os troços com o índice mais alto são os troços suspeitos.

### O que se faz nesta fase

Cada membro implementa uma arquitetura diferente. Todos usam os mesmos dados, o mesmo treino e a mesma avaliação. No fim, o grupo tem uma tabela que compara as arquiteturas de forma justa. A tabela tem o erro de previsão, o número de parâmetros, o tempo de treino e o tempo de inferência.

| Membro | Arquitetura | Ficheiro que crias | Nome da classe | Nome no `--model` |
| --- | --- | --- | --- | --- |
| A | MLP | `models/mlp.py` | `MLP` | `mlp` |
| B | 1D-CNN | `models/cnn.py` | `CNN1D` | `cnn` |
| C | LSTM e GRU | `models/lstm.py` e `models/gru.py` | `LSTM` e `GRU` | `lstm` e `gru` |
| D | Transformer pequeno, até cerca de 100 mil parâmetros | `models/transformer.py` | `Transformer` | `transformer` |

### O que já está feito

Já não precisas de tratar dos dados. O pré-processamento está feito, revisto e aprovado. O treino e a avaliação também já estão feitos e são iguais para todos. Só tens de escrever o teu modelo e de o treinar com os comandos deste guia.

### Prazos

- **Sexta, 20 nov.** O teu modelo corre e consegue aprender um só batch (passo 3).
- **Segunda, 23 nov.** Primeira corrida com a configuração base (passo 4).
- **Quinta, 26 nov.** Afinação feita e resultado final nos 7 folds (passos 5 e 6).
- **Sexta, 27 nov.** Tabela comparativa fechada. Depois desta data não se fazem experiências novas.

## 2. Palavras que vais encontrar

- **Janela.** Um bocado de 70 segundos de uma viagem. Os primeiros 60 segundos são a entrada da rede. Os 10 seguintes são o que ela tem de prever.
- **Batch.** Um conjunto de 256 janelas que a rede processa de uma vez.
- **Época.** Uma passagem completa por todas as janelas de treino.
- **Treino, validação e teste.** As viagens estão separadas em três grupos. A rede aprende com as de treino. A validação serve para decidir quando parar e qual a melhor configuração. O teste só serve para o número final. Explicado em detalhe na secção 3.
- **Fold.** Uma das 7 partes em que as 66 viagens estão divididas. O `--test-fold` escolhe que fold é o teste. Explicado em detalhe na secção 3.
- **Normalização.** Os valores são transformados para ficarem numa escala parecida, à volta de 0. O código faz isto sozinho, e as métricas finais voltam a km/h e m/s2.
- **Seed.** O número que fixa o acaso: os pesos iniciais e a ordem dos batches. Com a mesma seed, o resultado repete-se. Usamos sempre a seed 0, que é o valor por omissão.
- **Paragem antecipada.** No fim de cada época, o código mede o erro na validação. Se o erro não melhorar durante 10 épocas seguidas, o treino para e fica guardada a melhor época. Isto evita que a rede decore o treino.
- **MAE.** O erro médio absoluto. Um MAE de 4,2 km/h quer dizer que a previsão da velocidade falha, em média, por 4,2 km/h. É a métrica principal.
- **RMSE.** Parecido com o MAE, mas castiga mais os erros grandes.
- **Passos observados.** O GPS só regista um ponto a cada 1 a 8 segundos. Os segundos do meio são preenchidos por interpolação. As métricas só contam os segundos em que houve mesmo um registo do GPS, para não avaliar a rede contra valores inventados.
- **Hiperparâmetro.** Uma escolha tua que não é aprendida, como o número de neurónios, o número de camadas ou o dropout.
- **Configuração.** Um conjunto de valores de hiperparâmetros.
- **Tag.** O nome que dás a uma configuração, por exemplo `h64`. Serve para os resultados de configurações diferentes não se apagarem uns aos outros.
- **Checkpoint.** O ficheiro `.pt` com os pesos da rede treinada. Fica na pasta `runs/`.

## 3. Treino, validação e teste

Os dados já estão divididos em treino, validação e teste. Não tens de separar nada: o código faz a divisão sozinho sempre que treinas ou avalias.

### Como está dividido

As 66 viagens estão repartidas por 7 grupos, chamados folds. Cada viagem está num só fold, e cada fold tem viagens dos dois veículos. Quando corres um comando com `--test-fold k`:

- o fold k é o **teste**;
- o fold a seguir, k+1, é a **validação**;
- os outros 5 folds são o **treino**.

Uma viagem nunca está em dois grupos ao mesmo tempo. A tabela mostra os 7 casos. Depois do fold 6 volta-se ao fold 0.

| `--test-fold` | Teste | Validação | Treino |
| --- | --- | --- | --- |
| 0 | fold 0 | fold 1 | folds 2, 3, 4, 5 e 6 |
| 1 | fold 1 | fold 2 | folds 0, 3, 4, 5 e 6 |
| 2 | fold 2 | fold 3 | folds 0, 1, 4, 5 e 6 |
| 3 | fold 3 | fold 4 | folds 0, 1, 2, 5 e 6 |
| 4 | fold 4 | fold 5 | folds 0, 1, 2, 3 e 6 |
| 5 | fold 5 | fold 6 | folds 0, 1, 2, 3 e 4 |
| 6 | fold 6 | fold 0 | folds 1, 2, 3, 4 e 5 |

### Os números do fold 0

O fold 0 é o que usas para afinar. Fica assim:

| Grupo | Folds | Viagens | Janelas | Parte das janelas |
| --- | --- | --- | --- | --- |
| Treino | 2 a 6 | 49 | 10 175 | 72% |
| Validação | 1 | 9 | 1 932 | 14% |
| Teste | 0 | 8 | 2 018 | 14% |

O `train.py` mostra os números do treino e da validação logo na primeira linha. Com o modelo linear é esta:

```
linear fold 0 seed 0: 4810 params, 10175 train / 1932 val windows
```

### Para que serve cada grupo

- **Treino.** A rede aprende os pesos com estas viagens. A normalização dos dados também é calculada só com elas.
- **Validação.** No fim de cada época, o código mede o erro nestas viagens. Serve para parar o treino na altura certa e para escolheres a melhor configuração.
- **Teste.** Serve só para o número final, que o `evaluate.py` calcula. Nunca o uses para escolher nada.

### Porque é que se divide por viagem

As janelas de uma viagem são quase iguais entre si: duas janelas seguidas partilham quase todos os 60 segundos. Se as janelas de uma viagem fossem umas para o treino e outras para o teste, a rede seria testada em segundos que já viu no treino. O erro pareceria mais pequeno do que é. Com a divisão por viagem, o teste é sempre feito em viagens que a rede nunca viu.

## 4. Preparar o computador

Fazes isto uma só vez. Os comandos são para o PowerShell do Windows.

1. **Clona o repositório.** Fica uma pasta `trabalho_redes_neuronais` no sítio onde corres o comando.

   ```powershell
   git clone https://github.com/Sal-Fs/trabalho_redes_neuronais.git
   cd trabalho_redes_neuronais
   ```

   Todos os comandos seguintes correm dentro desta pasta.

2. **Instala as bibliotecas.**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Guarda os dados fora do repositório.** Copia os 13 ficheiros `telemetry_*.csv` para uma pasta tua, por exemplo `C:\dados\iamgr`. Os dados são privados e nunca vão para o git.

4. **Gera os dados processados.** Troca o caminho pelo da tua pasta. Demora uns segundos.

   ```powershell
   python preprocess.py --raw "C:\dados\iamgr" --out data/processed/v1
   ```

   No fim deves ver, entre outras, esta linha:

   ```
   trips kept: V1 42, V2 24
   ```

5. **Confirma que os teus dados são iguais aos do grupo.**

   ```powershell
   python freeze.py
   ```

   Tens de ver `data match frozen v1`. Se aparecer outra coisa, não treines e avisa o grupo.

6. **Confirma que está tudo a funcionar.**

   ```powershell
   python -m pytest -q tests
   ```

   Tem de acabar com `passed` e sem `failed`. É normal aparecerem 2 testes `skipped`.

## 5. Escrever o teu modelo

### O que a rede recebe

A entrada `x` tem a forma `[batch, 60, 8]`. São 60 segundos, e em cada segundo há 8 valores:

1. a velocidade;
2. a aceleração;
3. a taxa de viragem (quanto o carro está a curvar);
4. o acelerómetro no eixo x;
5. o acelerómetro no eixo y;
6. o acelerómetro no eixo z;
7. uma marca que vale 1 se nesse segundo houve um registo real do GPS e 0 se o valor foi interpolado;
8. os segundos que passaram desde o último registo real do GPS.

O último segundo da janela (posição 59) é sempre um registo real do GPS.

### O que a rede devolve

A saída tem de ter a forma `[batch, 10, 1]`. São os 10 segundos seguintes, com 1 valor em cada um: **quanto a velocidade vai mudar** em relação ao último segundo da entrada. Por exemplo, se o carro vai a 50 km/h e a rede prevê que daqui a 3 segundos vai a 44 km/h, o valor para o segundo 3 corresponde a uma descida de 6 km/h. O valor vem numa escala própria, e não precisas de saber qual é.

A rede não prevê a aceleração diretamente. O código calcula-a a partir das velocidades previstas. Também não precisas de converter nada: o `train.py` e o `evaluate.py` voltam a pôr tudo em km/h e m/s2.

Prever a mudança, e não a velocidade inteira, ajuda a rede. A parte fácil, a velocidade atual, já está na entrada. A rede só tem de aprender o que vai mudar.

### A forma da classe

O ficheiro `models/linear.py` é o exemplo mais pequeno que funciona. Abre-o e usa-o como ponto de partida. A tua classe segue sempre esta forma:

```python
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_features, t_in, t_out, n_targets, hidden=128, dropout=0.1):
        super().__init__()
        self.t_out = t_out
        self.n_targets = n_targets
        # aqui crias as camadas, por exemplo nn.Linear, nn.Conv1d, nn.LSTM

    def forward(self, x):
        # x tem a forma [batch, t_in, n_features], ou seja [batch, 60, 8]
        # ...
        # y tem de acabar com batch * t_out * n_targets valores, ou seja 10 por janela
        return y.view(-1, self.t_out, self.n_targets)   # forma [batch, 10, 1]
```

- Os quatro primeiros argumentos do `__init__` (`n_features`, `t_in`, `t_out` e `n_targets`) são sempre estes e são passados pelo código. Valem 8, 60, 10 e 1.
- Os argumentos seguintes são os teus hiperparâmetros. Dá-lhes sempre um valor por omissão. Mudas o valor na linha de comando com `--hp`, por exemplo `--hp hidden=256`.
- Não normalizes os dados dentro do modelo. Já chegam normalizados e com os valores extremos cortados.

### Dicas para cada arquitetura

- **MLP.** Achata a entrada com `x.flatten(1)`, que dá `[batch, 480]`. Passa por camadas `nn.Linear` com ativação (por exemplo `nn.ReLU`) e dropout. A última camada tem 10 saídas.
- **1D-CNN.** O `nn.Conv1d` espera `[batch, canais, tempo]`, por isso começa com `x.transpose(1, 2)`, que dá `[batch, 8, 60]`. Depois das convoluções, achata ou faz pooling e acaba numa `nn.Linear` com 10 saídas.
- **LSTM e GRU.** Usa `nn.LSTM(n_features, hidden, num_layers, batch_first=True)`. A saída tem a forma `[batch, 60, hidden]`. Fica com o último segundo, `out[:, -1, :]`, e passa-o por uma `nn.Linear` com 10 saídas. A GRU é igual, com `nn.GRU`. Cada uma fica no seu ficheiro: a LSTM em `models/lstm.py` e a GRU em `models/gru.py`.
- **Transformer.** Projeta os 8 valores para `d_model` com uma `nn.Linear`. Soma uma codificação de posição, por exemplo um `nn.Parameter` com a forma `[1, 60, d_model]`. Usa `nn.TransformerEncoder` com `batch_first=True` e fica com o último segundo ou com a média dos 60. Acaba numa `nn.Linear` com 10 saídas. Com `d_model` 32 ou 64, 2 camadas e 4 cabeças, ficas abaixo dos 100 mil parâmetros.

### Quantos parâmetros tem o modelo

O `train.py` escreve o número logo na primeira linha. Modelos pequenos chegam, porque há poucos dados (cerca de 10 mil janelas de treino). Entre 10 mil e 100 mil parâmetros é um bom ponto de partida.

## 6. Confirmar que o modelo aprende

Antes de treinar a sério, confirma que o modelo consegue decorar um só batch. Se não conseguir, há um erro no modelo, por exemplo uma forma errada ou uma camada mal ligada.

```powershell
python train.py --model mlp --overfit-batch
```

Troca `mlp` pelo nome do teu modelo. O código treina 300 vezes no mesmo batch e escreve a perda de 50 em 50 passos. Com o modelo linear, o fim é este:

```
overfit linear on 256 windows: first loss 0.70623, final 0.03997 (5.7% of first)
```

A perda final deve ficar abaixo de 10% da primeira. Quanto maior o modelo, mais perto de 0 deve chegar.

## 7. Primeira corrida

```powershell
python train.py --model mlp --tag base
```

Enquanto treina, aparece uma linha por época. Esta é a última época do modelo linear:

```
epoch  49  train_loss 0.3969  val_mae_kmh 4.169  0.3s
```

- `train_loss` é a perda no treino. Deve descer.
- `val_mae_kmh` é o erro médio da velocidade na validação, em km/h. É o número que importa.
- `0.3s` é o tempo que a época demorou.
- Quando uma época bate o melhor resultado até aí, a linha acaba com `*`.

No fim aparece o resumo do modelo linear:

```
best epoch 39/49  val_mae_kmh 4.143  train 15.3s  -> runs\linear_f0_s0.pt
```

O checkpoint fica em `runs/` e o resultado fica numa linha nova de `results/train_log.csv`.

### O teu modelo é bom?

Compara o teu `val_mae_kmh` com o do modelo linear no mesmo fold:

| Referência | Erro médio da velocidade no fold 0 |
| --- | --- |
| Persistência (prever que a velocidade não muda) | 5,64 km/h no teste |
| Modelo linear | 4,14 km/h na validação e 4,19 km/h no teste |

O teu modelo deve ficar abaixo do linear. Se não ficar, não é um desastre, mas tem de ser explicado no relatório.

## 8. Afinar os hiperparâmetros

Agora experimentas configurações diferentes. Cada configuração tem uma tag diferente:

```powershell
python train.py --model mlp --tag h256 --hp hidden=256
python train.py --model mlp --tag h256d3 --hp hidden=256 --hp dropout=0.3
```

- Podes repetir o `--hp` para mudar vários hiperparâmetros.
- Usa no máximo **10 configurações**, tal como os outros. Assim a comparação é justa.
- Muda uma ou duas coisas de cada vez, para perceberes o efeito de cada uma.
- Bons candidatos são o tamanho das camadas, o número de camadas, o dropout e, para quem usa convoluções, o tamanho do kernel.
- Afina sempre no fold 0, que é o valor por omissão.

Para escolher a melhor, abre `results/train_log.csv` (no Excel, por exemplo). Cada linha é uma corrida. Escolhe a configuração com o menor `best_val_mae_kmh`.

**Nunca escolhas pelo teste.** Se escolheres a configuração que tem melhor resultado no teste, o número final deixa de ser honesto.

## 9. Resultado final nos 7 folds

### Porquê 7 folds

O teste do fold 0 tem só 8 viagens, e uma delas vale metade dos segundos avaliados. Um resultado só no fold 0 depende muito dessa viagem. Treinando nos 7 folds, cada uma das 66 viagens é testada uma vez, por um modelo que nunca a viu. O resultado fica muito mais fiável, e estas mesmas corridas servem depois para o índice de anomalia.

### Como fazer

Com a configuração escolhida, treina nos 7 folds. Exemplo para a configuração `h256`:

```powershell
foreach ($k in 0..6) { python train.py --model mlp --tag h256 --hp hidden=256 --test-fold $k }
```

Depois avalia os 7 checkpoints no teste. Repara no `${k}` com chavetas, que o PowerShell precisa aqui:

```powershell
foreach ($k in 0..6) { python evaluate.py runs\mlp-h256_f${k}_s0.pt }
```

Cada avaliação escreve uma linha em `results/results.csv`. Para ver os 7 folds juntos:

```powershell
python evaluate.py --summary
```

O resumo tem uma linha por modelo e configuração:

- `folds` é o número de folds avaliados. Tem de ser 7.
- `mae_speed` é o erro médio da velocidade em todas as viagens. É o número da tabela comparativa.
- `fold_mae_sd` diz quanto o erro varia de fold para fold.
- `better_than_linear` diz em quantos folds o teu modelo bateu o linear, por exemplo `6/7`.

Nos 7 folds, o modelo linear tem um erro médio de 4,04 km/h e a persistência 5,32 km/h.

## 10. Enviar para o GitHub

Faz sempre `git pull` antes de avaliar e envia logo a seguir. Assim não há conflitos nos ficheiros de resultados, que são partilhados.

```powershell
git pull
git add models/mlp.py results/results.csv results/train_log.csv
git commit -m "MLP: resultado final nos 7 folds"
git push
```

Troca `models/mlp.py` pelo teu ficheiro. Os checkpoints (`runs/`) e os dados (`data/`) ficam só no teu computador, e o `.gitignore` já os deixa de fora.

## 11. Regras

- **Não alteres** `preprocess.py`, `data.py`, `train.py` nem `evaluate.py`. Se achares que algo está mal, diz ao grupo, e muda-se para todos ao mesmo tempo.
- **Afina no fold 0** e faz o resultado final nos 7 folds.
- **Escolhe pela validação**, nunca pelo teste.
- **No máximo 10 configurações** por arquitetura.
- **Não mudes** `--lr`, `--batch-size`, `--epochs`, `--patience` nem `--seed` sem o grupo combinar. São iguais para todos.
- **Toma notas** do que experimentaste, do resultado e do porquê. Vai fazer falta para o relatório.
- **Os dados, as figuras e os mapas são privados.** Não os mostres fora do grupo.

## 12. Quando algo corre mal

- **`ModuleNotFoundError: model 'mlp' needs models/mlp.py`.** O ficheiro não existe ou tem outro nome. Confirma o nome na tabela da secção 1.
- **`has no class MLP`.** O ficheiro existe, mas a classe tem outro nome. O nome tem de ser exatamente o da tabela.
- **`unexpected keyword argument`.** Passaste com `--hp` um nome que o teu `__init__` não tem.
- **Erro de formas (`shape`, `size mismatch`).** Escreve `print(x.shape)` no `forward` para ver a forma em cada passo, e depois apaga o `print`.
- **A perda fica `nan` ou dispara.** Experimenta `--hp` com menos neurónios ou mais dropout. Se continuar, avisa o grupo.
- **O modelo não melhora em relação ao linear.** Confirma primeiro o passo 3. Depois experimenta um modelo mais pequeno, porque com poucos dados os modelos grandes decoram o treino.
- **O treino é muito lento.** Os dados são pequenos e o CPU chega. Se uma época demorar mais de um minuto, o modelo é provavelmente grande demais.
- **`data match frozen v1` não aparece.** Os teus dados são diferentes dos do grupo. Confirma que copiaste os 13 CSV e volta a correr o `preprocess.py`.
- **O `evaluate.py` diz que não encontra o ficheiro.** Confirma o nome em `runs/`. O nome é `<modelo>-<tag>_f<fold>_s0.pt`.

## 13. O que vem a seguir

- **Análise de erros (semana de 30 nov).** Cada membro estuda onde o seu modelo erra mais: a que velocidades, em que horizontes e em que viagens.
- **Índice de anomalia.** Usa as 7 corridas finais do modelo escolhido, avaliadas com `--save-steps`. Os detalhes estão no `README.md`, na secção sobre o índice.
