"""Avaliação Contextual Externa — pré-calculada em Python e embutida no dashboard (100% offline no HTML).

Para cada viagem com alerta do Detetor Neural Próprio da Equipa:
  Etapa 1 — meteorologia histórica (Open-Meteo Archive) na hora e coordenadas do pico da anomalia;
  Etapa 2 — registos oficiais de via/buracos/obras (não há feed oficial aberto com histórico por data →
            "Sem registo oficial ..."), com o OpenStreetMap (Overpass) como fonte pública complementar;
  Etapa 3 — parecer: se ANTHROPIC_API_KEY existir (variável de ambiente ou ficheiro .env na raiz) e houver
            internet, o parecer é pedido ao serviço externo com dados agregados (sem traço GPS); caso contrário
            usa-se um gerador contextual local determinístico. Nenhum erro é mostrado no dashboard.

Resultados de rede ficam em cache em results/anomalia/cache_contexto.json para não repetir pedidos.
A chave nunca é escrita em ficheiros nem no HTML.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request

OFFICIAL_NONE = "Sem registo oficial de buracos/obras encontrado para este local/data"
OFFICIAL_DETAIL = ("Não há API/feed oficial público e aberto (Infraestruturas de Portugal, câmaras municipais) com "
                   "histórico de ocorrências, obras ou buracos por data; nenhum registo oficial foi encontrado para "
                   "este ponto e data.")
METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
OVERPASS_URLS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
                 "https://overpass.kumi.systems/api/interpreter"]
EXTERNAL_MODEL = "claude-opus-5-5"
CACHE_FILE = "results/anomalia/cache_contexto.json"
UA = {"User-Agent": "trabalhoRN-dashboard/1.0"}

WMO = {0: "céu limpo", 1: "pouco nublado", 2: "parcialmente nublado", 3: "encoberto", 45: "nevoeiro",
       48: "nevoeiro com geada", 51: "chuvisco fraco", 53: "chuvisco", 55: "chuvisco forte", 56: "chuvisco gelado",
       57: "chuvisco gelado forte", 61: "chuva fraca", 63: "chuva", 65: "chuva forte", 66: "chuva gelada",
       67: "chuva gelada forte", 71: "neve fraca", 73: "neve", 75: "neve forte", 77: "grãos de neve",
       80: "aguaceiros fracos", 81: "aguaceiros", 82: "aguaceiros fortes", 85: "aguaceiros de neve",
       86: "aguaceiros de neve fortes", 95: "trovoada", 96: "trovoada com granizo", 99: "trovoada com granizo forte"}
ADVERSE = {45, 48, 51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 71, 73, 75, 77, 80, 81, 82, 85, 86, 95, 96, 99}


# ---------------------------------------------------------------- .env
def load_env(path=".env"):
    """Lê KEY=VALUE de um .env (sem dependências). Não sobrepõe variáveis já definidas no ambiente."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


# ---------------------------------------------------------------- cache + HTTP
class _Cache:
    def __init__(self, path):
        self.path, self.data = path, {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self.data = json.load(f)
            except (OSError, json.JSONDecodeError):
                self.data = {}

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        self.data[k] = v

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=1)


def _get_json(url, data=None, timeout=15):
    req = urllib.request.Request(url, data=data, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ---------------------------------------------------------------- Etapa 1: meteorologia
def _hour(iso):
    return iso[:13]  # "AAAA-MM-DDTHH"


def meteo(lat, lon, t0, t1, tpeak, cache):
    key = f"meteo_raw|{lat:.3f}|{lon:.3f}|{t0[:13]}|{t1[:13]}"
    from datetime import datetime, timedelta, timezone
    d0 = datetime.strptime(t0, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    frm = d0 - timedelta(hours=3)
    q = urllib.parse.urlencode({"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
                                "start_date": frm.strftime("%Y-%m-%d"), "end_date": t1[:10],
                                "hourly": "temperature_2m,precipitation,weather_code,wind_speed_10m,wind_gusts_10m",
                                "timezone": "UTC"})
    rows = cache.get(key)  # cache dos dados horários em bruto; a análise é sempre recalculada
    if rows is None:
        try:
            j = _get_json(f"{METEO_URL}?{q}", timeout=20)
            H = j["hourly"]
            rows = [{"h": H["time"][k][:13], "temp": H["temperature_2m"][k], "p": H["precipitation"][k] or 0.0,
                     "code": H["weather_code"][k], "gust": H["wind_gusts_10m"][k] or 0.0}
                    for k in range(len(H["time"]))]
        except Exception as e:  # sem internet, tempo esgotado, resposta inesperada
            return {"ok": False, "adverse": None, "summary": "Meteorologia não consultada (sem ligação no momento "
                                                             "da geração do dashboard).", "_err": type(e).__name__}
        cache.put(key, rows)
    h0, h1, hf = _hour(t0), _hour(t1), frm.strftime("%Y-%m-%dT%H")
    during = [r for r in rows if h0 <= r["h"] <= h1]
    before = [r for r in rows if hf <= r["h"] < h0]
    if not during:
        return {"ok": False, "adverse": None, "summary": "Meteorologia sem dados para a hora da viagem."}
    peak = next((r for r in rows if r["h"] == _hour(tpeak)), during[0])
    conds = list(dict.fromkeys(WMO.get(r["code"], f"código {r['code']}") for r in during))
    m = {"ok": True, "source": "Open-Meteo Archive (reanálise ERA5, horária)",
         "precip_trip_mm": round(sum(r["p"] for r in during), 1), "precip_max_mm_h": round(max(r["p"] for r in during), 1),
         "precip_3h_before_mm": round(sum(r["p"] for r in before), 1),
         "gust_max_kmh": round(max(r["gust"] for r in during)),
         "temp_min": round(min(r["temp"] for r in during)), "temp_max": round(max(r["temp"] for r in during)),
         "conditions": conds,
         "peak_hour": {"h": peak["h"].replace("T", " ") + ":00 UTC", "condition": WMO.get(peak["code"], "—"),
                       "precip_mm": peak["p"], "temp": peak["temp"]}}
    reasons = []
    if m["precip_trip_mm"] >= 0.5 or m["precip_max_mm_h"] >= 0.3:
        reasons.append(f"chuva ({m['precip_trip_mm']} mm durante a viagem)")
    if any(r["code"] in ADVERSE for r in during):
        reasons.append(", ".join(c for c in conds if not re.search("limpo|nublado|encoberto", c)))
    if m["precip_3h_before_mm"] >= 1:
        reasons.append(f"piso possivelmente molhado ({m['precip_3h_before_mm']} mm nas 3 h anteriores)")
    if m["gust_max_kmh"] >= 50:
        reasons.append(f"rajadas até {m['gust_max_kmh']} km/h")
    m["adverse"], m["reasons"] = bool(reasons), reasons
    m["summary"] = ("Condições adversas: " + "; ".join(reasons) + ".") if reasons else (
        f"Sem chuva nem condições adversas ({m['precip_trip_mm']} mm, rajada máx. {m['gust_max_kmh']} km/h, "
        f"{m['temp_min']}–{m['temp_max']} °C, {', '.join(conds)}).")
    return m


# ---------------------------------------------------------------- Etapa 2: via / buracos
def via(lat, lon, cache, state):
    official = {"found": False, "text": OFFICIAL_NONE, "detail": OFFICIAL_DETAIL}
    key = f"via|{lat:.4f}|{lon:.4f}"
    hit = cache.get(key)
    if hit:
        return {"official": official, "osm": hit}
    osm = {"ok": False, "summary": "Fonte pública complementar (OpenStreetMap) não consultada."}
    if state.get("overpass_down"):
        return {"official": official, "osm": osm}
    R = 250
    q = (f"[out:json][timeout:20];("
         f'way(around:{R},{lat},{lon})["highway"="construction"];'
         f'way(around:{R},{lat},{lon})["construction"];'
         f'way(around:{R},{lat},{lon})["smoothness"~"^(bad|very_bad|horrible|very_horrible|impassable)$"];'
         f'node(around:{R},{lat},{lon})["hazard"];'
         f'node(around:{R},{lat},{lon})["traffic_calming"];'
         f");out tags center 40;")
    for u in OVERPASS_URLS:
        try:
            j = _get_json(u, data=urllib.parse.urlencode({"data": q}).encode(), timeout=12)
            el = j["elements"]
        except Exception:
            continue
        tg = [e.get("tags", {}) for e in el]
        works = sum(1 for t in tg if t.get("highway") == "construction" or t.get("construction"))
        bad = sum(1 for t in tg if t.get("smoothness") and not t.get("construction"))
        haz = sum(1 for t in tg if t.get("hazard"))
        calm = sum(1 for t in tg if t.get("traffic_calming"))
        summ = (f"OpenStreetMap (estado atual, não histórico), raio {R} m: {works} obra(s), {bad} troço(s) com piso "
                f"degradado, {haz} perigo(s)." if works + bad + haz else
                f"OpenStreetMap (estado atual, não histórico): nada mapeado num raio de {R} m.")
        if calm:
            summ += f" {calm} redutor(es) de velocidade (lombas/passadeiras elevadas) por perto."
        osm = {"ok": True, "works": works, "bad_surface": bad, "hazards": haz, "traffic_calming": calm, "summary": summ}
        cache.put(key, osm)
        return {"official": official, "osm": osm}
    state["overpass_down"] = True  # não insistir nas viagens seguintes desta geração
    return {"official": official, "osm": osm}


# ---------------------------------------------------------------- Etapa 3a: gerador contextual local
def _direction(ctx):
    slow = fast = brake = model_err = False
    for e in ctx["detetor"]["episodios"]:
        if e["habitual_kmh"] is not None:
            slow |= e["velocidade_media_kmh"] < e["habitual_kmh"] - 5
            fast |= e["velocidade_media_kmh"] > e["habitual_kmh"] + 5
        brake |= e["causa_principal"].startswith("Aceleração")
        model_err |= e["causa_principal"].startswith("Erro")
    for a in ctx.get("alertas_estatisticos", []):
        if a["tipo"] == "brake":
            brake = True
        elif a["direcao"] == "abaixo":
            slow = True
        else:
            fast = True
    return slow, fast, brake, model_err


def local_opinion(ctx):
    veh, m, road = ctx["veiculo"], ctx["meteorologia"], ctx["via"]
    slow, fast, brake, model_err = _direction(ctx)
    osm = road["osm"]
    road_issue = osm.get("ok") and (osm.get("works", 0) + osm.get("bad_surface", 0) + osm.get("hazards", 0)) > 0
    st = ctx["estilos_veiculo"]
    multi = (f"O veículo {veh} tem {st['contido']} viagem(ns) de ritmo contido, {st['habitual']} habitual(is) e "
             f"{st['rápido']} de ritmo rápido" + (" — compatível com mais de um condutor." if ctx["multi_condutor"] else "."))
    drv = ["Confirmar quem conduziu (outro condutor ou troca de condutor face ao habitual).",
           "Estado do condutor: cansaço, pressa, distração, hora do dia ou motivo da viagem."]
    veh_chk = ["Travões e ABS (pastilhas, discos)." if brake else "Luzes de aviso e códigos OBD no painel.",
               "Pneus: pressão, desgaste e alinhamento.",
               "Sensores de telemetria (GPS/IMU): fixação e calibração."]
    if slow:
        veh_chk.insert(1, "Motor/transmissão: perda de potência, modo de segurança, carga ou reboque.")
    if m.get("ok") and m.get("adverse") and (slow or brake):
        return {"conclusao": "meteo", "titulo": "O tempo explica provavelmente a anomalia",
                "texto": f"{m['summary']} Abrandar ou travar mais com chuva/piso molhado é o comportamento esperado."
                         + (" Houve também troços acima do habitual, que o tempo não explica." if fast else ""),
                "verificar": drv[:1] if fast else []}
    if road_issue and (slow or brake):
        return {"conclusao": "via", "titulo": "As condições da via podem explicar a anomalia",
                "texto": f"O tempo não justifica. {OFFICIAL_NONE}, mas {osm['summary']} A fonte pública não é oficial "
                         "nem histórica — confirmar se a obra/piso degradado existia na data.",
                "verificar": ["Confirmar no local ou junto da autarquia o estado da via nessa data.", drv[0]]}
    m_txt = ("O tempo não justifica (sem chuva nem condições adversas)." if m.get("ok") and not m.get("adverse") else
             f"Houve {'; '.join(m.get('reasons', []))}, mas isso não explica um ritmo acima do habitual."
             if m.get("ok") else "A meteorologia não pôde ser confirmada — conclusão provisória.")
    o_txt = (f"{OFFICIAL_NONE}" + ("" if not osm.get("ok") or road_issue else
                                   " e a fonte pública também não mostra obras/buracos no local") + ".")
    if fast and not slow and not brake:
        lean = ("A viagem foi mais rápida do que o habitual do veículo: a hipótese mais provável é outro condutor, "
                "troca de condutor ou o estado do condutor (uma avaria raramente torna o carro mais rápido).")
        chk = drv + veh_chk[-1:]
    elif slow:
        lean = ("Ritmo abaixo do habitual sem tempo nem via que o justifiquem: aponta para outro condutor (mais "
                "contido) ou o estado do condutor, ou para uma anomalia/manutenção no veículo.")
        chk = drv + veh_chk
    elif brake:
        lean = ("Travagens/acelerações fora do habitual sem tempo nem via que as justifiquem: estilo de outro "
                "condutor ou estado do condutor, ou verificação dos travões e sensores do veículo.")
        chk = drv + veh_chk
    else:
        lean = ("O padrão desta viagem foi difícil de prever para os modelos (manobras ou ritmo atípicos) sem causa "
                "externa aparente: comportamento do condutor ou leitura dos sensores." if model_err else
                "Padrão de condução invulgar sem causa externa aparente: condutor ou veículo.")
        chk = drv + veh_chk
    if osm.get("ok") and osm.get("traffic_calming") and brake:
        lean += " Há redutores de velocidade perto do ponto, o que pode explicar parte das travagens."
    return {"conclusao": "condutor_veiculo", "titulo": "Por exclusão: condutor ou veículo",
            "texto": f"{m_txt} {o_txt} {lean} {multi}", "verificar": chk}


# ---------------------------------------------------------------- Etapa 3b: avaliação externa (opcional)
SYSTEM = ("És um analista de telemetria automóvel. Recebes dados agregados de uma viagem (sem traço GPS): o alerta do "
          "detetor neural de anomalias da equipa, o padrão habitual do veículo (que pode ter mais de um condutor), a "
          "meteorologia histórica e o estado da consulta de registos de via/buracos. Investiga em 3 etapas: "
          "1) meteorologia; 2) via e buracos; 3) se o tempo não justificar e não houver registo oficial, conclui por "
          "exclusão entre condutor (outro condutor, troca de condutor ou estado do condutor) e veículo "
          "(anomalia/manutenção). Não inventes dados e não te identifiques nem menciones o nome de nenhum assistente, "
          "modelo ou empresa. Escreve em português de Portugal, simples e direto, até ~220 palavras, com os títulos "
          "markdown (###): Resumo; Meteorologia; Via e buracos; Conclusão (grau de confiança: baixo/médio/alto); "
          "O que verificar (lista curta).")
_NAME_RE = re.compile(r"(?i)\b(claude|anthropic)\b")


def _sanitize(text):
    return _NAME_RE.sub("avaliação externa", text)


def external_opinion(ctx, key, cache, state):
    if state.get("external_off"):
        return None
    payload = json.dumps(ctx, ensure_ascii=False, sort_keys=True)
    ck = "ext|" + EXTERNAL_MODEL + "|" + hashlib.sha256((SYSTEM + payload).encode()).hexdigest()[:20]
    hit = cache.get(ck)
    if hit:
        return hit
    try:
        import anthropic
    except ImportError:
        state["external_off"] = "pacote 'anthropic' não instalado (pip install anthropic)"
        return None
    client = anthropic.Anthropic(api_key=key, max_retries=2, timeout=180.0)
    req = dict(model=EXTERNAL_MODEL, max_tokens=16000, output_config={"effort": "medium"}, system=SYSTEM,
               messages=[{"role": "user", "content": "Dados agregados da viagem (JSON):\n" + payload}])
    try:
        try:  # fallback do servidor em caso de recusa (beta); repete sem ele se a conta/SDK não o suportar
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **req)
        except (TypeError, anthropic.BadRequestError):
            resp = client.messages.create(**req)
    except anthropic.AuthenticationError:
        state["external_off"] = "chave inválida"
        return None
    except anthropic.PermissionDeniedError:
        state["external_off"] = "chave sem permissão"
        return None
    except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        state.setdefault("external_errors", []).append(type(e).__name__)
        return None
    if resp.stop_reason == "refusal":
        return None
    text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
    if not text:
        return None
    out = {"texto_md": _sanitize(text), "truncado": resp.stop_reason == "max_tokens"}
    cache.put(ck, out)
    return out


# ---------------------------------------------------------------- orquestração
def build(cases, log=print, cache_path=CACHE_FILE):
    """cases: {trip_id: ctx_base} com focus {lat, lon, t}, t0, t1 e os restantes campos agregados.

    Devolve {trip_id: {"fonte": "externa"|"local", "meteo", "via", "parecer"}} (sem erros nem chaves).
    """
    load_env()
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    cache, state = _Cache(cache_path), {}
    out = {}

    def stage12(tid):
        c = cases[tid]
        f = c.pop("_focus")
        m = meteo(f["lat"], f["lon"], c["inicio_utc"], c["fim_utc"], f["t"], cache)
        v = via(f["lat"], f["lon"], cache, state)
        return tid, m, v

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for tid, m, v in ex.map(stage12, sorted(cases)):
            cases[tid]["meteorologia"] = {k: v_ for k, v_ in m.items() if not k.startswith("_")}
            cases[tid]["via"] = v

    def stage3(tid):
        ctx = cases[tid]
        loc = local_opinion(ctx)
        ext = None
        if key:
            ctx_ext = {**ctx, "conclusao_local": {k: loc[k] for k in ("conclusao", "titulo", "texto")}}
            ext = external_opinion(ctx_ext, key, cache, state)
        return tid, loc, ext

    with cf.ThreadPoolExecutor(max_workers=4 if key else 1) as ex:
        for tid, loc, ext in ex.map(stage3, sorted(cases)):
            ctx = cases[tid]
            out[tid] = {"fonte": "externa" if ext else "local", "meteo": ctx["meteorologia"], "via": ctx["via"],
                        "parecer": {**loc, **({"texto_md": ext["texto_md"]} if ext else {})}}
    cache.save()
    n_ext = sum(1 for v in out.values() if v["fonte"] == "externa")
    n_met = sum(1 for v in out.values() if v["meteo"].get("ok"))
    msg = f"  contexto: {len(out)} viagens com alerta · meteorologia {n_met}/{len(out)} · "
    if not key:
        msg += "sem ANTHROPIC_API_KEY no .env → gerador contextual local"
    elif state.get("external_off"):
        msg += f"avaliação externa desativada ({state['external_off']}) → gerador local"
    else:
        msg += f"avaliação externa {n_ext}/{len(out)}"
        if state.get("external_errors"):
            msg += f" (falhas: {', '.join(sorted(set(state['external_errors'])))})"
    log(msg)
    return out
