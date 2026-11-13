# Projeto 2: código comum

Esta pasta tem tudo o que os quatro modelos partilham: pré-processamento, janelas, divisão por viagem, treino, avaliação, troços e figuras de caracterização. Todos treinam e avaliam da mesma maneira. Assim, as diferenças na tabela de resultados vêm da arquitetura e não do código à volta.

Cada membro escreve só a classe do seu modelo em `models/`. Não alterem os outros ficheiros por conta própria. Uma alteração ao pré-processamento passa a ser uma nova versão dos dados, combinada no grupo, e todos voltam a gerar os dados e a correr os modelos.

## Preparar os dados

1. Instalem as dependências.

   ```bash
   pip install -r requirements.txt
   ```

2. Gerem os dados processados a partir da pasta com os `telemetry_*.csv`. Demora cerca de 6 s.

   ```bash
   python preprocess.py --raw "<pasta com os CSV>" --out data/processed/v1
   ```

   A saída deve terminar assim:

   ```
   raw rows 19402 -> per-second records 19256 -> 1 Hz rows 62778
   trips kept: V1 42, V2 24
   chunks 92, invalid fixes used 0, rows with missing accelerometer 0
   ```

3. Confirmem que os vossos dados são iguais à versão congelada.

   ```bash
   python freeze.py
   ```

   A resposta certa é `data match frozen v1`. Se der diferença, não treinem e falem com quem mantém os dados.

4. Gerem a tabela de troços.

   ```bash
   python segments.py
   ```

5. Corram os testes. A variável `IAMGR_RAW` aponta para a pasta de CSV e ativa os dois testes que comparam com os dados brutos.

   ```bash
   IAMGR_RAW="<pasta com os CSV>" python -m pytest -q tests
   ```

   Com `IAMGR_RAW` definida passam 35 testes. Sem ela, 2 ficam ignorados.

A pasta `data/` está no `.gitignore`, tal como `figuras/`, `runs/` e `results/steps/`. Os dados são privados. Não os ponham em nenhum repositório público nem em serviços externos, e não publiquem nada que identifique veículos ou percursos.

## Escrever o vosso modelo

Criem o ficheiro que o registo em `models/__init__.py` espera para o vosso nome.

| Nome em `--model` | Ficheiro | Classe |
| --- | --- | --- |
| `mlp` | `models/mlp.py` | `MLP` |
| `cnn` | `models/cnn.py` | `CNN1D` |
| `lstm` | `models/rnn.py` | `LSTM` |
| `gru` | `models/rnn.py` | `GRU` |
| `transformer` | `models/transformer.py` | `Transformer` |

A classe recebe `(n_features, t_in, t_out, n_targets, **hparams)` e o `forward` transforma `x` com forma `[batch, 60, 8]` em `[batch, 10, 2]`. Tudo em unidades normalizadas. `models/linear.py` é o exemplo mais pequeno que cumpre este contrato.

Antes de treinar a sério, confirmem que o modelo consegue memorizar um batch. A perda final deve ficar muito abaixo da inicial.

```bash
python train.py --model lstm --overfit-batch --hparams '{"hidden": 64}'
```

## Treinar

```bash
python train.py --model lstm --seed 0 --test-fold 0 --tag h64 --hparams '{"hidden": 64}'
```

O treino é igual para todos: Huber sobre os 10 passos, Adam, gradiente limitado a norma 1 e paragem antecipada pelo MAE da velocidade na validação, só nos passos observados. As opções `--lr`, `--weight-decay`, `--batch-size`, `--epochs` e `--patience` existem, mas usem as mesmas que o resto do grupo, salvo acordo.

`--tag` dá nome a cada configuração de hiperparâmetros. Sem ela, a corrida seguinte do mesmo modelo, fold e seed escreve por cima da anterior. Cada corrida grava o checkpoint em `runs/<modelo>-<tag>_f<fold>_s<seed>.pt` e uma linha em `results/train_log.csv`, com o melhor MAE na validação. A afinação escolhe-se por esse ficheiro e nunca pelo teste.

## Avaliar

```bash
python evaluate.py --baselines --test-fold 0
python evaluate.py runs/lstm-h64_f0_s0.pt runs/lstm-h64_f0_s1.pt
```

Cada avaliação escreve ou substitui uma linha em `results/results.csv`, identificada por corrida, seed e fold. A linha tem o MAE e o RMSE da velocidade e da aceleração nos passos observados, o MAE por horizonte, o número de parâmetros, o tempo de treino e o tempo de inferência por janela. Este ficheiro não tem coordenadas e vai para o repositório. Façam pull antes de avaliar e commit logo a seguir, para evitar conflitos.

O tempo de treino inclui a validação de cada época. O tempo de inferência é medido em batches de 256 no CPU de quem corre, por isso só se compara entre corridas feitas na mesma máquina.

## Regras para a comparação ser justa

- A tabela de comparação usa `test_fold=0`, `t_in=60`, `t_out=10` e as sementes 0 a 4.
- Os hiperparâmetros escolhem-se pela validação, em `results/train_log.csv`, com o mesmo número de configurações para cada modelo.
- As métricas usam só os passos com observação GPS real, em km/h e m/s2. O `evaluate.py` já o faz.
- Um modelo que não bata a persistência diz-se no relatório.

## Índice de criticidade por troço

O fold 0 sozinho não chega para o índice, porque as viagens de teste dele não deixam nenhuma célula com 5 ou mais viagens. Treinem o modelo escolhido com `--test-fold` de 0 a 6 e avaliem cada checkpoint com `--save-steps`.

```bash
python evaluate.py runs/lstm-h64_f3_s0.pt --save-steps
```

Cada ficheiro em `results/steps/` tem uma linha por janela e horizonte, com viagem, veículo, instante, `cell_id`, rumo, a marca `edge`, a marca `obs`, os valores previstos e reais e o resíduo `resid_speed_kmh`. Juntando os 7 ficheiros, cada viagem fica prevista por um modelo que nunca a viu.

`segments.py` define as passagens por célula e grava `data/processed/v1/cells.parquet`. Uma passagem é uma sequência contínua de pelo menos 3 s de uma viagem dentro da mesma célula, sem os primeiros e os últimos 300 m de cada viagem. Uma célula é reportável com 5 ou mais passagens. A versão v1 tem 6 008 passagens e 595 células reportáveis, com uma mediana de 6 passagens por célula. A função `assign_passes` dá o identificador de passagem de cada linha da série, para agregar resíduos por passagem.

## Figuras de caracterização

```bash
python -I caracterizacao.py --raw "<pasta com os CSV>" --processed data/processed/v1 --out figuras
```

O script grava 8 figuras em `figuras/` e escreve na consola os números que cada uma mostra, para citar no relatório. São elas: os intervalos entre registos, a distribuição da velocidade, a condução por hora, a duração e a distância das viagens, o acelerómetro por veículo, as observações reais face às interpoladas, as passagens por célula e o mapa das células. O mapa mostra o traçado dos percursos. Não o publiquem até o docente confirmar o que pode ir para o relatório e para a apresentação.

## Usar os dados num notebook

Para explorar fora do `train.py`, `get_loaders` devolve os mesmos loaders que o treino usa.

```python
from data import get_loaders, target_steps

train_dl, val_dl, test_dl, scaler, series, split = get_loaders(test_fold=0, seed=0)
for x, y, y_obs, anchor in train_dl:
    ...  # x [256, 60, 8], y [256, 10, 2] normalizados, y_obs [256, 10]
```

`scaler.inverse_targets` passa as previsões para km/h e m/s2. `target_steps(series, anchors, 10)` devolve uma linha por janela e horizonte, pela mesma ordem de `pred[..., 0].ravel()`.

## Referência

### Janelas

Cada janela termina num segundo com observação real (a âncora). A entrada são os 60 s até à âncora, inclusive. O alvo são os 10 s seguintes. A janela inteira fica dentro de um só bloco contínuo de uma viagem, e a velocidade máxima nesses 70 s tem de chegar a 5 km/h, para excluir janelas de veículo parado.

### Entradas

| Coluna | Unidade | Como se obtém |
| --- | --- | --- |
| `speed_kmh` | km/h | Velocidade GPS, interpolada linearmente entre observações válidas |
| `accel_ms2` | m/s2 | Diferença para trás da velocidade a 1 Hz |
| `yaw_rate_dps` | graus/s | Diferença para trás do rumo; 0 abaixo de 5 km/h; limitada a 45 |
| `acc_x_mg`, `acc_y_mg`, `acc_z_mg` | mG | Última leitura do acelerómetro até esse segundo |
| `obs` | 0 ou 1 | 1 se houve observação GPS válida nesse segundo |
| `since_obs_s` | s | Segundos desde a última observação válida |

A posição e a hora não entram no modelo, de propósito. O modelo prevê a partir da dinâmica do veículo, e o efeito do local fica no resíduo, que é o que o índice mede.

A normalização é robusta, (x - mediana) / IQR, ajustada só nas viagens de treino do fold escolhido. O acelerómetro é normalizado por veículo e o resto com estatísticas globais. `obs` não é normalizado.

### Alvos

`speed_kmh` e `accel_ms2` nos segundos t+1 a t+10.

### Divisão

As 66 viagens estão em 7 folds, por viagem, estratificados por veículo e equilibrados em tempo em movimento. Com `test_fold=k`, o teste é o fold k, a validação é o fold (k+1) mod 7 e o treino são os outros 5. No fold 0 isto dá 10 183, 1 934 e 2 019 janelas, de 49, 9 e 8 viagens.

### Ficheiros em `data/processed/v1`

- `series.parquet` tem uma linha por segundo, ordenada por viagem e instante. Além das entradas, traz `trip_id`, `vehicle`, `chunk_id`, `fold`, `t_utc`, `lat`, `lon`, `heading_deg`, `cell_id`, `dist_from_start_m`, `dist_to_end_m`, `edge`, `ev_green` e `ev_overspeed`.
- `trips.parquet` tem uma linha por viagem, com veículo, fold, início, duração, distância, número de observações e de blocos.
- `cells.parquet` tem uma linha por célula com passagens, escrito por `segments.py`.
- `meta.json` guarda todos os limiares usados e as contagens por veículo e por fold.

`cell_id` é a célula de 200 m de uma grelha fixa (latitude de referência 40,6). `edge` marca os primeiros e os últimos 300 m de cada viagem, que o índice exclui.

`data_fingerprint.json`, na raiz, guarda a impressão digital de `series.parquet` e `trips.parquet` na versão congelada. `freeze.py` compara-a com os dados locais. Só se regrava com `python freeze.py --write` quando o grupo aprovar uma nova versão.

## Decisões e porquê

| O que os dados mostram | O que o pré-processamento faz |
| --- | --- |
| Com 0 satélites (2 500 registos), o GPS dá velocidade 0 e posição congelada, mesmo em andamento | Registos com menos de 4 satélites contam como GPS em falta, não como paragens |
| Amostragem irregular, quase sempre entre 1 e 8 s (mediana de 4 s no V1 e de 2 s no V2) | Grelha de 1 Hz, com `obs` e `since_obs_s` para o modelo saber que valores são reais |
| Interpolar pode pôr informação do futuro na entrada | As janelas terminam numa observação, as diferenças são para trás e o rumo só é levado para a frente. Um teste reconstrói viagens cortadas na âncora e exige valores iguais |
| 246 falhas de 30 a 300 s com a ignição ligada | Falha acima de 30 s parte o bloco e nenhuma janela a atravessa. Exceção: até 120 s com o veículo parado nas duas pontas |
| Medianas do acelerómetro com sinais opostos nos eixos x e y entre os dois veículos | Normalização do acelerómetro por veículo |
| Os mesmos percursos repetem-se ao longo dos dias | Divisão por viagem, nunca por janela. A normalização só vê viagens de treino |
| Veículos estacionados enviam um registo por hora | Viagens separadas por falhas acima de 300 s, sem as pontas paradas, e só com 120 s e 500 m ou mais |

## Valores de referência

No fold 0, sobre os 5 241 passos de alvo observados, o `evaluate.py` dá estes valores.

| Corrida | MAE velocidade (km/h) | RMSE velocidade (km/h) | MAE aceleração (m/s2) |
| --- | --- | --- | --- |
| Persistência | 5,64 | 8,61 | 0,32 |
| Aceleração constante | 6,17 | 9,67 | 0,37 |
| `linear` (seed 0) | 4,50 | 6,71 | 0,26 |

O `linear` treina em cerca de 8 s e serve para confirmar que o circuito funciona. Uma arquitetura que não bata o `linear` tem de ser explicada no relatório.

## Limitações conhecidas

- Só 25% das linhas a 1 Hz são observações reais. Em média, 2,6 dos 10 passos de alvo de cada janela são observados, e 20 janelas de teste do fold 0 não têm nenhum.
- Há poucas paragens nos dados. Dentro das viagens, só 152 de 16 006 observações válidas têm velocidade 0. O equipamento regista pouco com o veículo parado. Por isso, um semáforo aparece mais como travagem e velocidade baixa do que como tempo parado.
- Os dois veículos circulam em zonas diferentes. Nenhuma célula tem passagens dos dois, e das 595 células reportáveis 571 são do V1 e 24 do V2. O teste de treinar no V1 e testar no V2 mede, ao mesmo tempo, a mudança de veículo e a mudança de zona.
- O V2 tem 24 viagens e cerca de 2,2 h de dados, e só 269 das 2 019 janelas de teste do fold 0. As métricas só do V2 vão ter muito ruído.
- Depois de normalizadas, algumas entradas têm caudas longas. No percentil 99,9, `yaw_rate_dps` chega a 25 e `accel_ms2` a 7,5. Se o treino ficar instável, limitem os valores dentro do modelo e digam-no no relatório.
- Uma célula de 200 m pode ter mais do que uma estrada e os dois sentidos. `heading_deg` está na série para quem quiser separar por sentido.
- `dist_from_start_m` mede em linha reta a distância nas falhas entre blocos, por isso fica um pouco abaixo da distância percorrida.
- `heading_deg` fica vazio antes do primeiro registo em movimento de cada bloco (899 linhas). Aí a taxa de viragem é 0. O rumo não entra no modelo.
