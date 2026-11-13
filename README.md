# Projeto 2: pré-processamento comum

Esta pasta tem o pré-processamento e o carregamento de dados que os quatro modelos usam. Todos treinam e avaliam sobre as mesmas janelas, a mesma divisão por viagem e a mesma normalização. Assim, as diferenças na tabela de resultados vêm da arquitetura e não dos dados.

Cada membro escreve só o seu modelo e o ciclo de treino. Não alterem `preprocess.py` nem `data.py` por conta própria. Uma alteração ao pré-processamento passa a ser a versão `v2`, combinada no grupo, e todos voltam a gerar os dados.

## Preparar os dados

1. Instalem as dependências.

   ```bash
   pip install -r requirements.txt
   ```

2. Gerem os dados processados a partir da pasta com os `telemetry_*.csv`. Demora cerca de 6 s e dá sempre os mesmos ficheiros.

   ```bash
   python preprocess.py --raw "<pasta com os CSV>" --out data/processed/v1
   ```

   A saída deve terminar assim:

   ```
   raw rows 19402 -> per-second records 19256 -> 1 Hz rows 62778
   trips kept: V1 42, V2 24
   chunks 92, invalid fixes used 0, rows with missing accelerometer 0
   ```

3. Corram os testes. A variável `IAMGR_RAW` aponta para a mesma pasta de CSV e ativa os dois testes que comparam com os dados brutos.

   ```bash
   IAMGR_RAW="<pasta com os CSV>" python -m pytest -q tests
   ```

   Com `IAMGR_RAW` definida passam 18 testes. Sem ela passam 16 e 2 ficam ignorados.

A pasta `data/` está no `.gitignore`. Os dados são privados. Não os ponham em nenhum repositório público nem em serviços externos, e não publiquem nada que identifique veículos ou percursos.

## Usar no vosso modelo

O modelo recebe `x` com forma `[batch, 60, 8]` e devolve `[batch, 10, 2]`. As 8 colunas de entrada estão em `FEATURES` e as 2 de saída em `TARGETS`.

```python
import numpy as np
import torch
from data import get_loaders, target_steps, FEATURES, TARGETS

train_dl, val_dl, test_dl, scaler, series, split = get_loaders(test_fold=0, seed=0)

model = MeuModelo(n_in=len(FEATURES), n_out=len(TARGETS))
loss_fn = torch.nn.HuberLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for x, y, y_obs, anchor in train_dl:
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
```

`y` vem normalizado, tal como `x`. `y_obs` diz que passos do alvo são observações reais e não valores interpolados. Para avaliar, voltem às unidades originais com `scaler.inverse_targets` e calculem as métricas só onde `y_obs` é verdadeiro.

```python
model.eval()
preds, trues, masks, anchors = [], [], [], []
with torch.no_grad():
    for x, y, y_obs, anchor in test_dl:
        preds.append(model(x).numpy())
        trues.append(y.numpy())
        masks.append(y_obs.numpy())
        anchors.append(anchor.numpy())

pred = scaler.inverse_targets(np.concatenate(preds))   # [n, 10, 2] em km/h e m/s2
true = scaler.inverse_targets(np.concatenate(trues))
mask = np.concatenate(masks)
mae_kmh = np.abs(pred[..., 0] - true[..., 0])[mask].mean()
```

Para pôr os resíduos no mapa, `target_steps` devolve uma linha por janela e por horizonte, pela mesma ordem de `pred[..., 0].ravel()`. Cada linha traz viagem, veículo, instante, latitude, longitude, `cell_id`, rumo e a marca `edge`.

```python
steps = target_steps(series, np.concatenate(anchors), split.t_out)
steps["residuo_kmh"] = (true[..., 0] - pred[..., 0]).ravel()
```

## Regras para a comparação ser justa

- A tabela de comparação usa `test_fold=0`, `t_in=60`, `t_out=10` e as sementes 0 a 4. Quem mudar estes valores reporta-o como experiência à parte.
- A paragem antecipada e a escolha de hiperparâmetros usam só `val_dl`. O `test_dl` serve só para o número final.
- O treino usa Huber sobre os 10 passos, interpolados incluídos. As métricas usam só os passos observados, em km/h e m/s2.
- O índice de criticidade não pode usar só o fold 0. As viagens de teste do fold 0 não deixam nenhuma célula com 5 ou mais viagens. Para o índice, treinem o modelo escolhido com `test_fold` de 0 a 6 e juntem as previsões de teste dos 7 folds. Cada viagem fica prevista por um modelo que nunca a viu, e passam a existir 574 células com 5 ou mais viagens.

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
- `meta.json` guarda todos os limiares usados e as contagens por veículo e por fold.

`cell_id` é a célula de 200 m de uma grelha fixa (latitude de referência 40,6). `edge` marca os primeiros e os últimos 300 m de cada viagem, que o índice exclui.

## Decisões e porquê

| O que os dados mostram | O que o pré-processamento faz |
| --- | --- |
| Com 0 satélites (2 500 registos), o GPS dá velocidade 0 e posição congelada, mesmo em andamento | Registos com menos de 4 satélites contam como GPS em falta, não como paragens |
| Amostragem irregular, mediana de 4 s entre registos, quase sempre entre 1 e 8 s | Grelha de 1 Hz, com `obs` e `since_obs_s` para o modelo saber que valores são reais |
| Interpolar pode pôr informação do futuro na entrada | As janelas terminam numa observação, as diferenças são para trás e o rumo só é levado para a frente. Um teste reconstrói viagens cortadas na âncora e exige valores iguais |
| 246 falhas de 30 a 300 s com a ignição ligada | Falha acima de 30 s parte o bloco e nenhuma janela a atravessa. Exceção: até 120 s com o veículo parado nas duas pontas |
| Acelerómetros montados com orientações diferentes nos dois veículos | Normalização do acelerómetro por veículo |
| Os mesmos percursos repetem-se ao longo dos dias | Divisão por viagem, nunca por janela. A normalização só vê viagens de treino |
| Veículos estacionados enviam um registo por hora | Viagens separadas por falhas acima de 300 s, sem as pontas paradas, e só com 120 s e 500 m ou mais |

## Valores de controlo

No fold 0, sobre os 5 241 passos de alvo observados, a persistência (a velocidade fica igual) tem MAE de 5,64 km/h e RMSE de 8,61 km/h. A aceleração constante fica pior, com MAE de 6,17 km/h e RMSE de 9,67 km/h. Um modelo que não bata a persistência não aprendeu nada útil. Estes números vieram de um script de verificação. Os oficiais saem do `evaluate.py`.

## Limitações conhecidas

- Só 26% das linhas a 1 Hz são observações reais. Em média, 2,6 dos 10 passos de alvo de cada janela são observados, e 20 janelas de teste do fold 0 não têm nenhum.
- Há poucas paragens nos dados. Dentro das viagens, só 152 de 16 006 observações válidas têm velocidade 0, e só 3,2% das linhas a 1 Hz estão abaixo de 1 km/h. O equipamento regista pouco com o veículo parado. Por isso, um semáforo aparece mais como travagem e velocidade baixa do que como tempo parado.
- O V2 tem 24 viagens e cerca de 2,2 h de dados, e só 269 das 2 019 janelas de teste do fold 0. As métricas só do V2 vão ter muito ruído.
- Depois de normalizadas, algumas entradas têm caudas longas. No percentil 99,9, `yaw_rate_dps` chega a 25 e `accel_ms2` a 7,5. Se o treino ficar instável, limitem os valores dentro do modelo e digam-no no relatório.
- Uma célula de 200 m pode ter mais do que uma estrada e os dois sentidos. `heading_deg` está na série para quem quiser separar por sentido.
- `dist_from_start_m` mede em linha reta a distância nas falhas entre blocos, por isso fica um pouco abaixo da distância percorrida.
- `heading_deg` fica vazio antes do primeiro registo em movimento de cada bloco (899 linhas). Aí a taxa de viragem é 0. O rumo não entra no modelo.
