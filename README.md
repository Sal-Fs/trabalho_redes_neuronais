# O veículo como sensor: deteção de problemas na via a partir da telemetria

Projeto Prático 2 de Redes Neuronais e Aprendizagem Profunda, Licenciatura em Inteligência Artificial e Ciência de Dados, Universidade da Beira Interior, ano letivo 2026/2027. Este repositório tem o código do trabalho, o [relatório técnico](Relatorio_final_Problemas_na_Via_v2.pdf), a [apresentação](apresentacao_defesa_v4.pptx) e o dashboard.

**Para ver o resultado sem instalar dependências**, vai a [Dashboard](#dashboard).

Usamos o veículo como sensor para encontrar problemas na via. Uma rede neuronal vê os últimos 60 s de condução e prevê a variação da velocidade nos 10 s seguintes, sem saber onde o carro está. Onde a rede erra sempre no mesmo sítio, em muitas passagens, a causa pode estar na estrada. Parte desse erro vem de infraestrutura conhecida, como rotundas, semáforos ou passadeiras, e é normal. O erro que sobra, agregado por troço de 200 m, é o índice de anomalia.

## Autores

| Membro | Número | Responsabilidade |
| --- | --- | --- |
| Carlota Santos | 51658 | MLP (`models/mlp.py`) e apresentação |
| Emmanoel Cardoso | 53570 | LSTM e GRU (`models/lstm.py`, `models/gru.py`) e painel Radar de Condução |
| Salvador Sequeira | 53912 | Pré-processamento, treino e avaliação comuns, modelo linear e Transformer (`models/transformer.py`) |
| Simão Abranches | 53682 | 1D-CNN (`models/cnn.py`) e relatório |

## Resultados

Erro de previsão da velocidade no teste, agregado nos 7 folds: cada viagem é prevista por um modelo que nunca a viu. Ordenado pelo MAE. Obtém-se com `python evaluate.py --summary`.

| Modelo | Configuração | Parâmetros | MAE (km/h) | RMSE (km/h) | MAE da aceleração (m/s2) | Desvio-padrão entre folds (km/h) | Folds em que bate o linear |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1D-CNN | `cnn-c64_l2` | 32 330 | 3,758 | 5,759 | 0,238 | 0,249 | 7/7 |
| Transformer | `transformer-d32` | 20 010 | 3,815 | 5,842 | 0,247 | 0,240 | 7/7 |
| GRU | `gru-h32_l2` | 10 698 | 3,829 | 5,927 | 0,242 | 0,239 | 7/7 |
| LSTM | `lstm-h48_l2_d2` | 30 442 | 3,833 | 5,933 | 0,243 | 0,277 | 6/7 |
| Linear | `linear` | 4 810 | 4,044 | 6,231 | 0,256 | 0,205 | n.a. |
| MLP | `mlp-h256d3` | 191 498 | 4,068 | 6,243 | 0,252 | 0,290 | 2/7 |
| Persistência | n.a. | 0 | 5,316 | 8,232 | 0,299 | 0,317 | 0/7 |
| Aceleração constante | n.a. | 0 | 5,935 | 9,434 | 0,348 | 0,207 | 0/7 |

- As quatro arquiteturas que leem a janela como sequência ficam 5% a 7% abaixo do linear. O MLP, que vê a janela como 480 números soltos, fica ao nível do linear.
- Entre essas quatro, a diferença máxima (0,075 km/h) é menor do que o desvio-padrão entre folds, e cada uma foi treinada com uma só seed. A ordem entre elas não é segura.
- Todos os modelos treinam em CPU, em média, em menos de 8 minutos por fold, e preveem uma janela em menos de 0,2 ms. Cada membro mediu os tempos no seu computador, por isso os tempos de `results/results.csv` não se comparam entre modelos.
- Com as previsões fora do treino, o erro é maior nas células com infraestrutura que obriga a parar. O desconto da infraestrutura por grupos não chegou para separar os troços anómalos: dos 20 troços com o índice mais alto, 19 têm infraestrutura a menos de 100 m. Os troços encontrados são candidatos a inspecionar e não problemas confirmados. A secção 10 do relatório tem a análise completa.

## O que está em cada ficheiro

| Ficheiro | Para que serve |
| --- | --- |
| `Relatorio_final_Problemas_na_Via_v2.pdf` | Relatório técnico |
| `apresentacao_defesa_v4.pptx` | Apresentação da defesa |
| `preprocess.py` | Lê os CSV brutos e gera os dados a 1 Hz em `data/processed/v1` |
| `freeze.py` e `data_fingerprint.json` | Confirmam que os dados gerados são iguais à versão congelada |
| `data.py` | Janelas, divisão em treino, validação e teste, normalização e loaders do PyTorch |
| `models/` | Um ficheiro por arquitetura e o registo dos modelos em `__init__.py` |
| `train.py` | Treina um modelo e grava o checkpoint em `runs/` |
| `evaluate.py` | Avalia checkpoints e referências, escreve em `results/results.csv` e grava os resíduos por passo |
| `segments.py` | Passagens por célula de 200 m, para o índice de anomalia |
| `caracterizacao.py` | Figuras de caracterização dos dados para o relatório |
| `gerar_dashboard.py` | Gera o dashboard a partir dos dados processados e de `results/steps/` |
| `anomalia.py` | Autoencoder denso em PyTorch, um por veículo, para a deteção de anomalias de condução |
| `contexto_externo.py` | Avaliação contextual das viagens com alerta: meteorologia, via e parecer |
| `figuras/dashboardRN.html` | Dashboard Radar de Condução já gerado |
| `results/results.csv` | Resultados no teste, um por corrida, seed e fold |
| `results/train_log.csv` | Melhor erro na validação de cada treino da afinação |
| `tests/` | Testes automáticos |
| `conftest.py` | Deixa os testes importar os módulos da raiz |
| `GUIA.md` | Guia que o grupo seguiu na fase das arquiteturas, com o protocolo explicado em linguagem simples |

## Dashboard

`figuras/dashboardRN.html` reproduz as 66 viagens no mapa, com a velocidade real, as previsões dos seis modelos, os rankings e o monitor de anomalias. Os resultados e os pareceres estão dentro do ficheiro. Abre em qualquer computador, **sem chave de API** e sem instalar dependências.

### Abrir noutro computador

1. Clonar o repositório, ou usar **Code > Download ZIP** no GitHub e extrair. A pré-visualização do GitHub não mostra o dashboard.
2. Na raiz do repositório, iniciar um servidor local. Só é preciso Python 3; se `python` não existir, usar `python3`.

   ```bash
   python -m http.server 8000 --bind 127.0.0.1
   ```

3. Abrir <http://localhost:8000/figuras/dashboardRN.html>. `Ctrl+C` para o servidor.

O servidor local evita que o OpenStreetMap recuse as imagens do mapa, o que pode acontecer ao abrir o ficheiro com duplo clique. É preciso internet para o mapa e para as bibliotecas Leaflet, Chart.js, Hammer.js e chartjs-plugin-zoom.

### Deteção de anomalias e avaliação contextual

Estes dois componentes são uma extensão posterior, não incluída no relatório final.

- **Deteção de anomalias.** Um autoencoder por veículo aprende o padrão habitual em janelas de 30 s. O erro de reconstrução dá um score de 0 a 100 %: Normal (< 50 %), Atenção (50 a 75 %) e Anomalia (≥ 75 %). Os scores são calculados fora do treino, com 5 folds por viagem em cada veículo.
- **Avaliação contextual.** Nas 13 viagens com alerta, junta a meteorologia histórica (Open-Meteo), dados da via (OpenStreetMap) e um parecer em texto. Tudo é calculado na geração. O HTML não contacta serviços de IA.

Os 13 pareceres do dashboard publicado foram **redigidos por um modelo de linguagem da Anthropic** a partir de dados agregados. São hipóteses geradas automaticamente. Um alerta indica um desvio face ao padrão do veículo e não identifica o condutor nem prova uma avaria ou um defeito na via.

### Gerar de novo

Esta parte precisa dos dados, que não estão no repositório: `data/processed/v1/` e os ficheiros de `results/steps/` (passos 2 a 7 de [Reproduzir](#reproduzir)).

```bash
python gerar_dashboard.py figuras/novo.html
```

Sem o argumento, o comando escreve por cima de `figuras/dashboardRN.html`. Os caminhos são relativos à pasta do projeto. Se `results/anomalia/` não existir, os autoencoders são treinados na altura, o que demorou menos de 30 s num portátil.

| Configuração | Parecer das viagens com alerta |
| --- | --- |
| Sem chave | Gerador local de regras. Não é preciso configurar nada |
| Com chave própria | Modelo de linguagem externo, ou a cache em `results/anomalia/cache_contexto.json`, se existir. Se o pedido falhar, usa o gerador local |

Para usar uma chave própria, instalar o pacote com `pip install anthropic` e definir a variável de ambiente `ANTHROPIC_API_KEY`, ou criar um ficheiro `.env` na raiz:

```
ANTHROPIC_API_KEY=a_vossa_chave
```

O `.env` está no `.gitignore` e **nunca deve ser partilhado**. A chave não é escrita no HTML nem na cache. Os pedidos ao modelo externo podem ter custos e levam dados agregados (scores, horas, velocidades e meteorologia), sem o traço GPS.

Com ou sem chave, o que faltar na cache é pedido ao Open-Meteo e ao OpenStreetMap (Overpass), e esses pedidos **incluem as coordenadas do ponto do alerta**. Para o evitar, gerar sem ligação à internet: o dashboard é criado na mesma, sem a meteorologia e os dados da via em falta.

## Entrega

O Moodle limita a submissão a 10 MB e o projeto completo, com dados e previsões, ocupa cerca de 60 MB. Por isso, o código, o relatório, a apresentação e o dashboard são entregues através do link deste repositório:

<https://github.com/Sal-Fs/trabalho_redes_neuronais>

O repositório é privado. Para abrir o link, a docente precisa de aceitar o convite de colaboradora enviado para a sua conta do GitHub.

## Dados e confidencialidade

Os dados são telemetria de uma unidade Teltonika FMC003 instalada em dois veículos, designados por V1 e V2, cedidos só para uso académico. Os ficheiros de dados não estão no repositório. As pastas `data/`, `runs/`, `results/steps/` e `results/anomalia/` estão no `.gitignore`, tal como `figuras/`, com uma exceção: `figuras/dashboardRN.html`. **O dashboard contém as coordenadas e as horas das viagens**, por isso o repositório tem de continuar privado. Os restantes ficheiros não têm coordenadas, horas das viagens nem identificadores dos veículos. A impressão digital dos dados guarda só somas e resumos por coluna. Nada que identifique veículos ou percursos deve ser publicado.

## Reproduzir

Os comandos correm na raiz do repositório. Os exemplos de ciclos estão em PowerShell. O treino corre em CPU.

1. Instalar as dependências.

   ```bash
   pip install -r requirements.txt
   ```

2. Gerar os dados processados a partir da pasta com os `telemetry_*.csv`. Demora cerca de 6 s.

   ```bash
   python preprocess.py --raw "<pasta com os CSV>" --out data/processed/v1
   ```

   A saída deve começar assim:

   ```
   raw rows 19402 -> per-second records 19256 -> 1 Hz rows 62778
   trips kept: V1 42, V2 24
   chunks 92, rows with missing accelerometer 0
   ```

3. Confirmar que os dados são iguais à versão congelada. A resposta certa é `data match frozen v1`.

   ```bash
   python freeze.py
   ```

4. Gerar a tabela de passagens por célula.

   ```bash
   python segments.py
   ```

5. Correr os testes. A variável `IAMGR_RAW` aponta para a pasta dos CSV e ativa os dois testes que comparam com os dados brutos. Com ela passam 43 testes; sem ela, 2 ficam ignorados.

   ```powershell
   $env:IAMGR_RAW = "<pasta com os CSV>"; python -m pytest -q tests
   ```

6. Treinar a configuração final de cada modelo nos 7 folds, com seed 0 e os parâmetros de treino por omissão.

   ```powershell
   foreach ($k in 0..6) {
     python train.py --model linear --test-fold $k
     python train.py --model mlp --tag h256d3 --hp hidden=256 --hp dropout=0.3 --test-fold $k
     python train.py --model cnn --tag c64_l2 --hp channels=64 --hp n_layers=2 --test-fold $k
     python train.py --model lstm --tag h48_l2_d2 --hp hidden=48 --hp num_layers=2 --hp dropout=0.2 --test-fold $k
     python train.py --model gru --tag h32_l2 --hp hidden=32 --hp num_layers=2 --hp dropout=0.1 --test-fold $k
     python train.py --model transformer --tag d32 --hp d_model=32 --hp ff=64 --test-fold $k
   }
   ```

   Cada corrida grava o checkpoint em `runs/<modelo>-<tag>_f<fold>_s<seed>.pt` e uma linha em `results/train_log.csv`.

7. Avaliar os checkpoints e as referências e ver o resumo. `--save-steps` grava os resíduos de cada passo em `results/steps/`, para o índice de anomalia.

   ```powershell
   $runs = "linear", "mlp-h256d3", "cnn-c64_l2", "lstm-h48_l2_d2", "gru-h32_l2", "transformer-d32"
   foreach ($r in $runs) { foreach ($k in 0..6) { python evaluate.py "runs\${r}_f${k}_s0.pt" --save-steps } }
   python evaluate.py --baselines --all-folds
   python evaluate.py --summary
   ```

8. Gerar as figuras de caracterização dos dados. O script grava 8 figuras em `figuras/` e escreve na consola os números que cada uma mostra. O mapa das células mostra o traçado dos percursos e não deve ser publicado fora do relatório.

   ```bash
   python -I caracterizacao.py --raw "<pasta com os CSV>" --processed data/processed/v1 --out figuras
   ```

## Protocolo da comparação

1. **Afinação no fold 0.** Cada arquitetura experimentou no máximo 10 configurações com `--test-fold 0` e escolheu a de menor MAE na validação. A escolha nunca olhou para o teste. As tabelas da afinação de cada modelo estão na secção 8 do relatório.
2. **Resultado final nos 7 folds.** A configuração escolhida treinou com `--test-fold` de 0 a 6 e seed 0, e cada checkpoint foi avaliado. A comparação usa o `--summary`.

O treino é igual para todos: perda Huber sobre os 10 passos do alvo, Adam, gradiente limitado a norma 1 e paragem antecipada pelo MAE da velocidade na validação, só nos passos observados.

Comparamos nos 7 folds e não só no fold 0 porque o fold 0 tem poucas viagens. Uma só viagem dá 50% dos passos avaliados no teste do fold 0, e o MAE da persistência varia entre 4,77 e 5,65 km/h de fold para fold. No fold 0 sozinho, uma diferença de 0,3 km/h entre arquiteturas não se distingue do acaso. Com os 7 folds, cada viagem conta uma vez no teste, e as mesmas corridas dão as previsões fora do treino de que o índice de anomalia precisa.

`--summary` junta os folds de cada corrida. O MAE e o RMSE juntos pesam cada fold pelo número de passos observados, por isso são o erro sobre todas as previsões fora do treino. `fold_mae_sd` é o desvio-padrão do MAE entre folds. `better_than_linear` conta em quantos folds a corrida bate o modelo linear.

Cada linha de `results/results.csv` é uma corrida, seed e fold de teste, com o MAE e o RMSE da velocidade e da aceleração nos passos observados, o MAE por horizonte, o número de parâmetros, o tempo de treino e o tempo de inferência por janela. A aceleração prevista calcula-se a partir das velocidades previstas. O tempo de treino inclui a validação de cada época. O tempo de inferência é medido em batches de 256 no CPU de quem corre.

## Contrato dos modelos

O registo em `models/__init__.py` liga cada nome de `--model` a uma classe.

| Nome em `--model` | Ficheiro | Classe |
| --- | --- | --- |
| `linear` | `models/linear.py` | `Linear` |
| `mlp` | `models/mlp.py` | `MLP` |
| `cnn` | `models/cnn.py` | `CNN1D` |
| `lstm` | `models/lstm.py` | `LSTM` |
| `gru` | `models/gru.py` | `GRU` |
| `transformer` | `models/transformer.py` | `Transformer` |

A classe recebe `(n_features, t_in, t_out, n_targets, **hparams)`, com os valores 8, 60, 10 e 1. O `forward` transforma `x` com forma `[batch, 60, 8]` em `[batch, 10, 1]`. A saída é a variação da velocidade em relação ao último segundo da entrada, dividida pela escala do alvo. Os hiperparâmetros passam-se com `--hp chave=valor`, que se pode repetir, e `--tag` dá nome a cada configuração.

`python train.py --model <nome> --overfit-batch` confirma que um modelo consegue memorizar um batch antes de treinar a sério. A perda final deve ficar muito abaixo da inicial.

## Índice de anomalia por troço

O repositório produz as duas entradas do índice:

- **Resíduos fora do treino.** `evaluate.py --save-steps` grava em `results/steps/` uma linha por janela e horizonte, com viagem, veículo, instante, `cell_id`, rumo, a marca `edge`, a marca `obs`, os valores previstos e reais e o resíduo `resid_speed_kmh`. Juntando os ficheiros dos 7 folds, cada viagem fica prevista por um modelo que nunca a viu.
- **Passagens por célula.** `segments.py` grava `data/processed/v1/cells.parquet`. Uma passagem é uma sequência contínua de pelo menos 3 s de uma viagem dentro da mesma célula, sem os primeiros e os últimos 300 m de cada viagem. Uma célula é reportável com 5 ou mais passagens. A versão v1 tem 6 008 passagens e 595 células reportáveis, com uma mediana de 6 passagens por célula. A função `assign_passes` dá o identificador de passagem de cada linha da série.

O índice usa só os passos com registo real do GPS (`obs == 1`) e fora das pontas das viagens, num só horizonte, para a mistura de horizontes não pesar na comparação entre células. O erro de cada célula é dividido pelo MAE do seu veículo, porque o V2 erra mais em todo o lado.

A infraestrutura conhecida é descontada assim:

1. **Marcar a infraestrutura.** A partir de um extrato offline do OpenStreetMap (Geofabrik, licença ODbL), lido localmente para nenhum percurso ir para serviços externos, marca-se em cada célula a infraestrutura a menos de 100 m: rotunda, semáforo, stop ou cedência de passagem, passadeira, lomba e cruzamento.
2. **Agrupar as células.** Cada célula fica no primeiro grupo que se lhe aplique: (a) obriga a parar ou quase; (b) obriga a abrandar; (c) só cruzamento; (d) sem infraestrutura. Um grupo com menos de 10 células reportáveis junta-se ao seguinte.
3. **Calcular o índice.** O índice de uma célula é o seu erro menos a mediana do erro das células do mesmo grupo.

Como verificação, entre os troços com o índice mais alto deve haver bem menos com infraestrutura do que no ranking pelo erro bruto. Nestes dados isso não aconteceu, como se resume em [Resultados](#resultados).

## Usar os dados num notebook

`get_loaders` devolve os mesmos loaders que o treino usa.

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

`data_fingerprint.json` guarda a impressão digital de `series.parquet` e `trips.parquet` na versão congelada, coluna a coluna. `freeze.py` compara-a com os dados locais e, se houver diferenças, diz em que colunas estão. As colunas de texto, inteiros e datas têm de ser exatamente iguais. As colunas decimais comparam-se por somas, com uma tolerância de uma parte em mil milhões, porque a interpolação e a trigonometria podem diferir no último bit entre Windows, Mac e Linux. Só se regrava com `python freeze.py --write` numa nova versão dos dados.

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

## Limitações conhecidas

- Só 25% das linhas a 1 Hz são observações reais. Em média, 2,6 dos 10 passos de alvo de cada janela são observados, e 19 janelas de teste do fold 0 não têm nenhum.
- Os passos avaliados não são uma amostra ao acaso do tempo. O equipamento regista mais vezes quando o rumo muda: no V1, 81% dos registos que chegam antes dos 4 s habituais vêm depois de uma mudança de rumo de 10 graus ou mais. As métricas pesam mais as curvas. Pela mesma razão, o MAE por horizonte não cresce sempre com o horizonte.
- A afinação usou a validação do fold 0, que é o fold 1. O fold 1 é depois teste numa das 7 corridas finais, o que dá uma pequena vantagem nesse fold.
- Cada configuração final foi treinada com uma só seed, por isso as diferenças entre as quatro arquiteturas sequenciais não são significativas.
- A velocidade bruta vem em km/h inteiros. A 1 s, um passo de 1 km/h é 0,28 m/s2, perto do MAE da aceleração da persistência (0,30 m/s2). As métricas de aceleração estão perto do limite da resolução.
- Há poucas paragens nos dados. Dentro das viagens, só 152 de 16 006 observações válidas têm velocidade 0. Por isso, um semáforo aparece mais como travagem e velocidade baixa do que como tempo parado.
- Os dois veículos circulam em zonas diferentes. Nenhuma célula tem passagens dos dois, e das 595 células reportáveis 571 são do V1 e 24 do V2.
- O V2 tem 24 viagens e cerca de 2,2 h de dados. As métricas só do V2 têm muito ruído.
- Uma célula de 200 m pode ter mais do que uma estrada e os dois sentidos. `heading_deg` está na série para quem quiser separar por sentido.
- `dist_from_start_m` mede em linha reta a distância nas falhas entre blocos, por isso fica um pouco abaixo da distância percorrida.
- `heading_deg` fica vazio antes do primeiro registo em movimento de cada bloco (899 linhas). Aí a taxa de viragem é 0. O rumo não entra no modelo.
