# Projeto: problemas na via a partir da telemetria

Trabalho prático 2 de Redes Neuronais e Aprendizagem Profunda. Usamos o veículo como sensor para encontrar problemas na via. Uma rede neuronal vê os últimos 60 s de condução e prevê a variação da velocidade nos 10 s seguintes, sem saber onde o carro está. Onde a rede erra sempre no mesmo sítio, em muitas passagens, a causa está na estrada. Parte desse erro vem de infraestrutura conhecida, como rotundas, semáforos ou passadeiras, e é normal. O erro que sobra, agregado por troço de 200 m, é o índice de anomalia. Os troços com o índice mais alto são os troços suspeitos.

## Por onde começar

- **Vais implementar um modelo?** Lê o [GUIA.md](GUIA.md). Explica em linguagem simples, passo a passo, tudo o que tens de fazer na fase das arquiteturas.
- **Precisas de um detalhe técnico?** Está neste README, a partir de [Preparar os dados](#preparar-os-dados).

Os dados, o treino e a avaliação já estão feitos e são iguais para todos. Cada membro escreve só a classe do seu modelo em `models/`. Assim, as diferenças na tabela de resultados vêm da arquitetura e não do código à volta.

Não alterem os outros ficheiros por conta própria. Uma alteração ao pré-processamento passa a ser uma nova versão dos dados, combinada no grupo, e todos voltam a gerar os dados e a correr os modelos.

## O que está em cada ficheiro

| Ficheiro | Para que serve |
| --- | --- |
| `GUIA.md` | Guia passo a passo da fase das arquiteturas |
| `preprocess.py` | Lê os CSV brutos e gera os dados a 1 Hz em `data/processed/v1` |
| `freeze.py` e `data_fingerprint.json` | Confirmam que os dados gerados são iguais à versão congelada |
| `data.py` | Janelas, divisão em treino, validação e teste, normalização e loaders do PyTorch |
| `models/` | Um ficheiro por arquitetura. `linear.py` é o exemplo mais pequeno |
| `train.py` | Treina um modelo e grava o checkpoint em `runs/` |
| `evaluate.py` | Avalia checkpoints e referências e escreve em `results/results.csv` |
| `segments.py` | Passagens por célula de 200 m, para o índice de anomalia |
| `caracterizacao.py` | Figuras de caracterização dos dados para o relatório |
| `results/results.csv` | Resultados no teste, um por corrida, seed e fold. Vai para o git |
| `results/train_log.csv` | Melhor erro na validação de cada treino, para a afinação. Vai para o git |
| `tests/` | Testes automáticos, com `python -m pytest -q tests` |
| `conftest.py` | Deixa os testes importar os módulos da raiz |

## Preparar os dados

1. Instalem as dependências.

   ```bash
   pip install -r requirements.txt
   ```

2. Gerem os dados processados a partir da pasta com os `telemetry_*.csv`. Demora cerca de 6 s.

   ```bash
   python preprocess.py --raw "<pasta com os CSV>" --out data/processed/v1
   ```

   A saída deve começar assim:

   ```
   raw rows 19402 -> per-second records 19256 -> 1 Hz rows 62778
   trips kept: V1 42, V2 24
   chunks 92, rows with missing accelerometer 0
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

   ```powershell
   $env:IAMGR_RAW = "<pasta com os CSV>"; python -m pytest -q tests
   ```

   No bash é `IAMGR_RAW="<pasta com os CSV>" python -m pytest -q tests`.

   Com `IAMGR_RAW` definida passam 43 testes. Sem ela, 2 ficam ignorados.

A pasta `data/` está no `.gitignore`, tal como `figuras/`, `runs/` e `results/steps/`. Os dados são privados. Não os ponham em nenhum repositório público nem em serviços externos, e não publiquem nada que identifique veículos ou percursos.

## Escrever o vosso modelo

Criem o ficheiro que o registo em `models/__init__.py` espera para o vosso nome. Cada modelo tem o seu ficheiro, por isso ninguém edita o ficheiro de outro membro nem o `models/__init__.py`.

| Nome em `--model` | Ficheiro | Classe |
| --- | --- | --- |
| `mlp` | `models/mlp.py` | `MLP` |
| `cnn` | `models/cnn.py` | `CNN1D` |
| `lstm` | `models/lstm.py` | `LSTM` |
| `gru` | `models/gru.py` | `GRU` |
| `transformer` | `models/transformer.py` | `Transformer` |

A classe recebe `(n_features, t_in, t_out, n_targets, **hparams)`, com os valores 8, 60, 10 e 1. O `forward` transforma `x` com forma `[batch, 60, 8]` em `[batch, 10, 1]`. A saída é a variação da velocidade em relação ao último segundo da entrada, dividida pela escala do alvo. `models/linear.py` é o exemplo mais pequeno que cumpre este contrato.

Antes de treinar a sério, confirmem que o modelo consegue memorizar um batch. A perda final deve ficar muito abaixo da inicial.

```bash
python train.py --model lstm --overfit-batch --hp hidden=64
```

## Treinar

```bash
python train.py --model lstm --seed 0 --test-fold 0 --tag h64 --hp hidden=64
```

O treino é igual para todos: Huber sobre os 10 passos do alvo, Adam, gradiente limitado a norma 1 e paragem antecipada pelo MAE da velocidade na validação, só nos passos observados. As opções `--lr`, `--weight-decay`, `--batch-size`, `--epochs` e `--patience` existem, mas usem as mesmas que o resto do grupo, salvo acordo.

Os hiperparâmetros do modelo passam-se com `--hp chave=valor`, que se pode repetir. Também existe `--hparams` com um objeto JSON, mas o PowerShell do Windows tira as aspas de dentro e o JSON chega inválido.

`--tag` dá nome a cada configuração de hiperparâmetros. Sem ela, a corrida seguinte do mesmo modelo, fold e seed escreve por cima da anterior. Cada corrida grava o checkpoint em `runs/<modelo>-<tag>_f<fold>_s<seed>.pt` e uma linha em `results/train_log.csv`, com o melhor MAE na validação.

## Avaliar

```bash
python evaluate.py runs/lstm-h64_f0_s0.pt
python evaluate.py --baselines --all-folds
python evaluate.py --summary
```

Cada avaliação escreve ou substitui uma linha em `results/results.csv`, identificada por corrida, seed e fold de teste. A linha tem o MAE e o RMSE da velocidade e da aceleração nos passos observados, o MAE por horizonte, o número de parâmetros, o tempo de treino e o tempo de inferência por janela. A aceleração prevista calcula-se a partir das velocidades previstas. Este ficheiro não tem coordenadas e vai para o repositório. Façam pull antes de avaliar e commit logo a seguir, para evitar conflitos.

`--summary` junta os folds de cada corrida. O MAE e o RMSE juntos pesam cada fold pelo número de passos observados, por isso são o erro sobre todas as previsões fora do treino. `fold_mae_sd` é o desvio-padrão do MAE entre folds. `better_than_linear` conta em quantos folds a corrida bate o modelo linear.

O tempo de treino inclui a validação de cada época. O tempo de inferência é medido em batches de 256 no CPU de quem corre, por isso só se compara entre corridas feitas na mesma máquina.

## Protocolo da comparação

1. **Afinação no fold 0.** Cada arquitetura experimenta no máximo 10 configurações com `--test-fold 0` e escolhe a de menor `best_val_mae_kmh` em `results/train_log.csv`. A escolha nunca olha para o teste.
2. **Resultado final nos 7 folds.** A configuração escolhida treina com `--test-fold` de 0 a 6 e seed 0, e cada checkpoint é avaliado. A comparação usa o `--summary`.

Comparamos nos 7 folds e não só no fold 0 porque o fold 0 tem poucas viagens. Uma só viagem dá 50% dos passos avaliados no teste do fold 0, e o MAE da persistência varia entre 4,77 e 5,65 km/h de fold para fold. Repetir o fold 0 com várias seeds só mediria a variação da inicialização, não esta. No fold 0 sozinho, uma diferença de 0,3 km/h entre arquiteturas não se distingue do acaso. Com os 7 folds, cada viagem conta uma vez no teste. As mesmas corridas dão as previsões fora do treino que o índice de anomalia precisa.

## Índice de anomalia por troço

Avaliem os 7 checkpoints do modelo escolhido com `--save-steps`.

```bash
python evaluate.py runs/lstm-h64_f3_s0.pt --save-steps
```

Cada ficheiro em `results/steps/` tem uma linha por janela e horizonte, com viagem, veículo, instante, `cell_id`, rumo, a marca `edge`, a marca `obs`, os valores previstos e reais e o resíduo `resid_speed_kmh`. Juntando os 7 ficheiros, cada viagem fica prevista por um modelo que nunca a viu.

`segments.py` define as passagens por célula e grava `data/processed/v1/cells.parquet`. Uma passagem é uma sequência contínua de pelo menos 3 s de uma viagem dentro da mesma célula, sem os primeiros e os últimos 300 m de cada viagem. Uma célula é reportável com 5 ou mais passagens. A versão v1 tem 6 008 passagens e 595 células reportáveis, com uma mediana de 6 passagens por célula. A função `assign_passes` dá o identificador de passagem de cada linha da série.

Regras para agregar os resíduos por célula, medidas na revisão do pré-processamento:

- Usem só os passos com `obs == 1`. Nos passos interpolados o valor real é inventado, e os resíduos aí são menores.
- Cada segundo observado aparece, em média, em 2,6 janelas, com horizontes diferentes. Fixem um horizonte ou façam a média por segundo antes de agregar. A mistura de horizontes, sozinha, explica 9% da variação do MAE entre células.
- Das 595 células reportáveis, 557 têm 5 ou mais passagens com pelo menos um passo observado.
- Há 14 falhas a meio de viagens com o veículo abaixo de 5 km/h dos dois lados. Parecem paragens de estacionamento e não estão marcadas como `edge`.
- Comparem o resíduo de cada célula com o número de passagens de treino nessa célula. O modelo não sabe a posição, mas pode aprender o padrão de condução dos percursos mais repetidos e errar menos neles.

### Descontar a infraestrutura conhecida

Uma travagem numa rotunda ou num semáforo é normal e não é um problema na via. Por isso o índice não é o erro bruto da célula.

1. **Marcar a infraestrutura.** A partir de um extrato offline do OpenStreetMap (Geofabrik, licença ODbL), marca-se em cada célula a infraestrutura que está dentro dela ou a menos de 100 m, porque a travagem começa antes: rotunda, semáforo, stop ou cedência de passagem, passadeira, lomba e cruzamento. O extrato é descarregado e lido localmente, para nenhum percurso ir para serviços externos.
2. **Agrupar as células.** Cada célula fica no primeiro grupo que se lhe aplique: (a) obriga a parar ou quase, ou seja, semáforo, rotunda, stop ou cedência; (b) obriga a abrandar, ou seja, passadeira ou lomba; (c) só cruzamento; (d) sem infraestrutura. Confirmem que cada grupo tem pelo menos 10 células reportáveis e, se não tiver, juntem-no ao seguinte.
3. **Calcular o índice.** O índice de anomalia de uma célula é o seu erro menos a mediana do erro das células do mesmo grupo. Uma célula é suspeita quando ali se abranda ou trava sem infraestrutura que o explique, ou muito mais do que noutras células do mesmo tipo.

O OpenStreetMap pode estar incompleto, e uma passadeira que lá não esteja faz uma célula normal parecer suspeita. Por isso os 20 troços mais suspeitos são inspecionados um a um, e o relatório chama-lhes candidatos e não problemas confirmados. Como verificação, entre os troços mais suspeitos deve haver bem menos com infraestrutura do que no ranking pelo erro bruto. Se não for assim, o desconto não está a funcionar.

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
    ...  # x [256, 60, 8], y [256, 10, 1], y_obs [256, 10]
```

`test_dl.dataset.decode(saida_do_modelo, anchors)` passa a saída do modelo para velocidade em km/h e aceleração em m/s2, com a forma `[n, 10, 2]`. `test_dl.dataset.truth(anchors)` devolve os valores reais e a marca dos passos observados. `target_steps(series, anchors, 10)` devolve uma linha por janela e horizonte, pela mesma ordem de `pred[..., 0].ravel()`.

## Referência

### Janelas

Cada janela termina num segundo com observação real (a âncora). A entrada são os 60 s até à âncora, inclusive. O alvo são os 10 s seguintes. A janela inteira fica dentro de um só bloco contínuo de uma viagem. A velocidade máxima na entrada tem de chegar a 5 km/h, para excluir janelas de veículo parado. A regra olha só para a entrada, para nenhuma janela ser escolhida pelo que acontece depois da âncora.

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

A normalização das entradas é robusta, (x - mediana) / IQR, ajustada só nas viagens de treino do fold escolhido, e depois limitada a ±10. O limite corta 1,3% dos valores da taxa de viragem, 0,8% do tempo desde a última observação e quase nada nas outras entradas. O acelerómetro é normalizado por veículo e o resto com estatísticas globais. `obs` não é normalizado.

### Alvo

O alvo é a velocidade nos segundos t+1 a t+10 menos a velocidade na âncora, dividida pelo IQR dessa variação nas janelas de treino (4,5 km/h no fold 0). A aceleração não é um alvo à parte, porque é uma função exata das velocidades: o `evaluate.py` calcula-a a partir das velocidades previstas.

A primeira versão usava a velocidade e a aceleração como dois alvos, com a escala das entradas. A escala da velocidade era 64 km/h e a da aceleração 0,28 m/s2, por isso a perda era quase toda aceleração. Num MLP de controlo (2 camadas de 128), o MAE da velocidade no teste do fold 0 era 5,43 km/h com esse alvo e passou a 4,29 km/h com o alvo atual.

### Divisão

As 66 viagens estão em 7 folds, por viagem, estratificados por veículo e equilibrados em tempo em movimento. Cada fold tem 6 viagens do V1 e 2 a 4 do V2. Com `test_fold=k`, o teste é o fold k, a validação é o fold (k+1) mod 7 e o treino são os outros 5. No fold 0 isto dá 10 175, 1 932 e 2 018 janelas (72%, 14% e 14%), de 49, 9 e 8 viagens. A secção 3 do [GUIA.md](GUIA.md) explica a divisão em linguagem simples, com a tabela dos 7 casos.

### Ficheiros em `data/processed/v1`

- `series.parquet` tem uma linha por segundo, ordenada por viagem e instante. Além das entradas, traz `trip_id`, `vehicle`, `chunk_id`, `fold`, `t_utc`, `lat`, `lon`, `heading_deg`, `cell_id`, `dist_from_start_m`, `dist_to_end_m`, `edge`, `ev_green` e `ev_overspeed`.
- `trips.parquet` tem uma linha por viagem, com veículo, fold, início, duração, distância, número de observações e de blocos.
- `cells.parquet` tem uma linha por célula com passagens, escrito por `segments.py`.
- `meta.json` guarda todos os limiares usados e as contagens por veículo e por fold.

`cell_id` é a célula de 200 m de uma grelha fixa. `edge` marca os primeiros e os últimos 300 m de cada viagem, que o índice exclui.

`data_fingerprint.json`, na raiz, guarda a impressão digital de `series.parquet` e `trips.parquet` na versão congelada, coluna a coluna. `freeze.py` compara-a com os dados locais e, se houver diferenças, diz em que colunas estão. As colunas de texto, inteiros e datas têm de ser exatamente iguais. As colunas decimais comparam-se por somas, com uma tolerância de uma parte em mil milhões. A interpolação e a trigonometria podem diferir no último bit entre Windows, Mac e Linux, e as coordenadas brutas, com 7 casas decimais, ficam muitas vezes na fronteira de um arredondamento. Só se regrava com `python freeze.py --write` quando o grupo aprovar uma nova versão.

## Decisões e porquê

| O que os dados mostram | O que o pré-processamento faz |
| --- | --- |
| Com 0 satélites (2 500 registos), o GPS dá velocidade 0 e posição congelada, mesmo em andamento | Registos com menos de 4 satélites contam como GPS em falta, não como paragens |
| Amostragem irregular, quase sempre entre 1 e 8 s (mediana de 4 s no V1 e de 2 s no V2) | Grelha de 1 Hz, com `obs` e `since_obs_s` para o modelo saber que valores são reais |
| Interpolar pode pôr informação do futuro na entrada | As janelas terminam numa observação, as diferenças são para trás e o rumo só é levado para a frente. Um teste reconstrói viagens cortadas na âncora e exige valores iguais. A revisão confirmou-o em 4 000 janelas ao acaso |
| 246 falhas de 30 a 300 s com a ignição ligada | Falha acima de 30 s parte o bloco e nenhuma janela a atravessa. Exceção: até 120 s com o veículo parado nas duas pontas |
| Medianas do acelerómetro com sinais opostos nos eixos x e y entre os dois veículos | Normalização do acelerómetro por veículo |
| Os mesmos percursos repetem-se ao longo dos dias | Divisão por viagem, nunca por janela. A normalização só vê viagens de treino |
| Veículos estacionados enviam um registo por hora | Viagens separadas por falhas acima de 300 s, sem as pontas paradas, e só com 120 s e 500 m ou mais |

## Valores de referência

O `evaluate.py` dá estes valores. O fold 0 é o que se usa na afinação. Os 7 folds juntos são a referência do resultado final.

| Corrida | MAE no teste do fold 0 (km/h) | MAE nos 7 folds (km/h) | RMSE nos 7 folds (km/h) | MAE da aceleração nos 7 folds (m/s2) |
| --- | --- | --- | --- | --- |
| Persistência | 5,64 | 5,32 | 8,23 | 0,30 |
| Aceleração constante | 6,17 | 5,94 | 9,43 | 0,35 |
| `linear` (seed 0) | 4,19 | 4,04 | 6,23 | 0,26 |

O `linear` treina em cerca de 16 s por fold. No fold 0, o melhor MAE na validação é 4,14 km/h. Uma arquitetura que não bata o `linear` tem de ser explicada no relatório.

## Limitações conhecidas

- Só 25% das linhas a 1 Hz são observações reais. Em média, 2,6 dos 10 passos de alvo de cada janela são observados, e 19 janelas de teste do fold 0 não têm nenhum.
- Os passos avaliados não são uma amostra ao acaso do tempo. O equipamento regista mais vezes quando o rumo muda: no V1, 81% dos registos que chegam antes dos 4 s habituais vêm depois de uma mudança de rumo de 10 graus ou mais. As métricas pesam mais as curvas. Pela mesma razão, o MAE por horizonte não cresce sempre com o horizonte, porque a mistura de passos muda de horizonte para horizonte.
- A afinação usa a validação do fold 0, que é o fold 1. O fold 1 é depois teste numa das 7 corridas finais, o que dá uma pequena vantagem nesse fold.
- A velocidade bruta vem em km/h inteiros. A 1 s, um passo de 1 km/h é 0,28 m/s2, perto do MAE da aceleração da persistência (0,30 m/s2). As métricas de aceleração estão perto do limite da resolução.
- Há poucas paragens nos dados. Dentro das viagens, só 152 de 16 006 observações válidas têm velocidade 0. O equipamento regista pouco com o veículo parado. Por isso, um semáforo aparece mais como travagem e velocidade baixa do que como tempo parado.
- Os dois veículos circulam em zonas diferentes. Nenhuma célula tem passagens dos dois, e das 595 células reportáveis 571 são do V1 e 24 do V2. O teste de treinar no V1 e testar no V2 mede, ao mesmo tempo, a mudança de veículo e a mudança de zona.
- O V2 tem 24 viagens e cerca de 2,2 h de dados. As métricas só do V2 vão ter muito ruído.
- Uma célula de 200 m pode ter mais do que uma estrada e os dois sentidos. `heading_deg` está na série para quem quiser separar por sentido.
- `dist_from_start_m` mede em linha reta a distância nas falhas entre blocos, por isso fica um pouco abaixo da distância percorrida.
- `heading_deg` fica vazio antes do primeiro registo em movimento de cada bloco (899 linhas). Aí a taxa de viragem é 0. O rumo não entra no modelo.
