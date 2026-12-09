# 🏎️ F1 Strategy Lab

**Tyre degradation modelling and Monte Carlo pit-strategy simulation on real Formula 1 race data.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-84%20passing-2EA043?logo=pytest&logoColor=white)](#testing)
[![Data](https://img.shields.io/badge/data-OpenF1-E10600)](https://openf1.org/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**[🇹🇷 Türkçe](#-türkçe) | [🇬🇧 English](#-english)**

![Degradation fits vs real laps](assets/figure_degradation.png)

---

## 🇬🇧 English

### The problem

A pit wall does not ask "what was the lap time on lap 37?" -- it asks **"how much is this
tyre losing per lap, and when does a stop pay for itself?"** Public F1 analytics rarely
answer that with a defensible number: lap-time charts are everywhere, but a model that
turns degradation into a pit-window decision, with an honest error bar, is not.

This project does three things:

1. **Cleans** real race data (fuel correction, safety-car exclusion, outlier rejection,
   empirical pit loss) so the numbers mean something.
2. **Fits** per-race, per-compound degradation curves that are physically constrained:
   tyres never get faster with age, and a short stint cannot pretend degradation is zero.
3. **Simulates** every plausible pit strategy thousands of times to produce a
   *distribution* of race times, not a single guess -- and reports which plan wins and why.

### What is in the app

| Page | What it answers |
|---|---|
| **Race overview** | What happened? Stint map for the whole field, lap-time trace with pit and safety-car laps marked, and a receipt for every lap that was dropped and why. |
| **Tyre degradation** | How fast is this tyre dying? Fitted curves over real laps, per-compound parameter table, pace distributions. |
| **Strategy simulator** | When should we stop? Monte Carlo over 1- and 2-stop plans, finishing-time distributions, win probability, and a deterministic lap trace of the chosen plan. |
| **Model lab** | Does degradation generalise to a race we have never seen? Leave-one-race-out benchmark of four estimators, reported as measured. |

![Strategy simulation](assets/figure_strategies.png)

### The honest finding

The Model Lab compares four estimators for predicting a stint's degradation rate, with
every fold holding out an entire race:

| Estimator | MAE (s/lap) | What it uses |
|---|---|---|
| **Race-field mean** | **0.045** | That race's own average for the compound |
| Shrunk race mean | 0.046 | Race mean pulled to the global prior by stint length |
| Global constant | 0.048 | One number per compound across all races |
| Gradient boosting | 0.056 | Compound, stint length, track temperature, race position, starting tyre age |

**Gradient boosting loses.** At this sample size degradation is dominated by the circuit
and the weekend, so the race's own field average carries more signal than any feature set.
That is why the simulator fits degradation **per race** and only uses the global prior as a
physical floor -- the benchmark chose the model, not the other way round.

This is also why the app reports MAE in **s/lap**: a tenth of a second per lap is worth
several seconds over a stint, so it is the number that actually drives the pit decision.

![Model benchmark](assets/figure_benchmark.png)

### Quick start

```bash
git clone https://github.com/utkumertgecgel/f1-strategy-lab.git
cd f1-strategy-lab
python -m venv .venv && .venv\Scripts\activate     # Windows
# source .venv/bin/activate                         # macOS / Linux
pip install -r requirements.txt

streamlit run app.py
```

The first launch fetches a race from the OpenF1 API and caches it under `data/raw/`.
Everything after that is offline.

### Command line

```bash
python -m scripts.prepare_data                    # warm the cache for the demo races
python -m scripts.prepare_data --year 2024 --all  # a whole season
python -m scripts.make_figures                    # regenerate the README figures
pytest -q                                         # 84 tests, no network needed
```

### How the maths works

**Fuel correction.** A car starts with ~110 kg of fuel and burns it roughly linearly, worth
about 0.03 s/kg. Every lap time is corrected to a fuel-neutral baseline before fitting, so
the degradation curve is not secretly a fuel curve:

```
lap_time_corr = lap_time - 0.030 * fuel_on_board(lap)
```

**Pit loss.** OpenF1's `lap_duration` excludes pit-lane time. The estimate starts from the
median `lane_duration` from the `pit` endpoint and adds a fixed entry/exit delta, then
clips to a physically plausible range. A naive `(in-lap + out-lap) / 2` underestimates the
loss badly -- that bug is caught by a regression test.

**Per-race compound fit.** A non-negative least squares quadratic in tyre age:

```
lap_time(age) = base + linear*age + quad*age^2      (linear, quad >= 0)
```

The fit is accepted only if it explains the data better than the noise level and produces a
physically meaningful rate; otherwise the compound prior is used and the table says
`field+prior`. The priors are documented in `src/degradation.py` and the tests assert that
degradation is never negative.

**Monte Carlo.** For each candidate plan:

```
race_time = sum over stints [ base(compound) + deg(age)*noise + fuel(lap) ]
            + stops * (pit_loss + noise) * safety_car_discount
            + safety_car_laps * 12s
```

Every candidate is simulated on the *same* random draws, so the comparison is paired, not
noisy. `win_prob` is the share of simulations in which a plan is the fastest of all
candidates -- which is what a strategist actually wants to maximise when the championship
position matters.

### Project layout

```
f1-strategy-lab/
├── app.py                    # Streamlit UI (4 pages)
├── src/
│   ├── openf1.py             # cached API client, retries, error handling
│   ├── race_data.py          # cleaning, stint reconstruction, pit loss, SC windows
│   ├── degradation.py        # constrained fits + leave-one-race-out benchmark
│   ├── strategy.py           # strategy enumeration, Monte Carlo, ranking
│   ├── charts.py             # Altair chart builders (pure functions)
│   └── config.py             # curated demo races, paths
├── scripts/
│   ├── prepare_data.py       # cache warmer / CLI
│   ├── make_figures.py       # README figure generation
│   └── smoke_test.py         # end-to-end pipeline check
├── tests/                    # 84 tests, fully offline
└── assets/                   # generated figures
```

### Testing

Tests never hit the network. They build synthetic races with known degradation rates and
verify that the pipeline recovers them, that a flat tyre cannot produce negative
degradation, that pit loss is clipped, that safety-car windows are detected and closed, and
that the ranking is internally consistent (monotonic means, valid probabilities).

```bash
pytest -q          # 84 passed
```

### Data, licensing and honesty

- **Data:** [OpenF1](https://openf1.org/) public API (sessions, laps, stints, pit, race
  control, weather). No scraping of F1 TV or paywalled telemetry.
- **Attribution:** this is an unofficial project and is not associated with Formula 1, the
  FIA or any team. F1 and related marks belong to Formula One Licensing B.V.
- **Limits of the model:** it ignores traffic, dirty air, driver skill differences under
  pressure, and track-specific overtaking difficulty. It models the *car's* race, not a
  driver's. Treat the numbers as a strategic prior, not a prediction.

---

## 🇹🇷 Türkçe

### Problem

Pit duvarı "37. turda tur zamanı kaçtı?" diye sormaz; **"bu lastik turda kaç saniye
kaybediyor ve pit ne zaman kendini amorti eder?"** diye sorar. Açık kaynak F1 analizlerinde
tur zamanı grafiği bolca var, ama degradasyonu savunulabilir bir hatayla pit kararına
çeviren bir model yok.

Bu proje üç şey yapar:

1. **Temizler:** yakıt düzeltmesi, safety car turlarının çıkarılması, aykırı değer ayıklama
   ve ampirik pit kaybı hesabı.
2. **Modeller:** yarış ve bileşik bazında, fiziksel olarak kısıtlı degradasyon eğrileri
   (lastik yaşlandıkça asla hızlanmaz; kısa stint "sıfır degradasyon" uyduramaz).
3. **Simüle eder:** her makul pit stratejisini binlerce kez koşturup tek bir tahmin yerine
   yarış süresi **dağılımı** üretir.

### Uygulama sayfaları

| Sayfa | Ne cevaplar |
|---|---|
| **Race overview** | Ne oldu? Tüm grid için stint haritası, pit ve safety car turları işaretli tur zamanı grafiği, elenen her turun gerekçesi. |
| **Tyre degradation** | Lastik ne kadar hızlı bitiyor? Gerçek turlar üzerine oturtulmuş eğriler, bileşik parametre tablosu, hız dağılımları. |
| **Strategy simulator** | Ne zaman pite girmeli? 1 ve 2 pitlik planlar üzerinde Monte Carlo, bitiş süresi dağılımları, kazanma olasılığı. |
| **Model lab** | Degradasyon hiç görülmemiş bir yarışa genelleniyor mu? Dört tahmincinin yarış-bazlı çapraz doğrulaması. |

### Dürüst bulgu

Model Lab'te degradasyon hızını tahmin eden dört yöntem, her katlamada bir yarışı tamamen
dışarıda bırakarak karşılaştırılır:

| Yöntem | MAE (s/tur) |
|---|---|
| **Yarışın kendi ortalama alan hızı** | **0.045** |
| Büzülmüş yarış ortalaması | 0.046 |
| Global sabit | 0.048 |
| Gradient boosting | 0.056 |

**Gradient boosting kaybediyor.** Bu örneklemde degradasyonu pist ve hafta sonu belirliyor;
yarışın kendi alan ortalaması, herhangi bir özellik setinden daha fazla sinyal taşıyor. Bu
yüzden simülatör degradasyonu **yarış bazında** fit ediyor ve global prior'ı yalnızca
fiziksel bir taban olarak kullanıyor. Modeli benchmark seçti, tersi değil.

### Kurulum

```bash
git clone https://github.com/utkumertgecgel/f1-strategy-lab.git
cd f1-strategy-lab
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
streamlit run app.py
```

İlk açılışta yarış verisi OpenF1'den çekilip `data/raw/` altına önbelleklenir; sonrası
tamamen çevrimdışı çalışır.

### Komutlar

```bash
python -m scripts.prepare_data                    # demo yarışları önbelleğe al
python -m scripts.prepare_data --year 2024 --all  # tüm sezon
python -m scripts.make_figures                    # README figürlerini üret
pytest -q                                         # 84 test, ağ gerekmez
```

### Veri, lisans ve sınırlar

- **Veri:** [OpenF1](https://openf1.org/) açık API'si. F1 TV veya ücretli telemetri
  kazınmaz.
- **Atıf:** Bu resmî olmayan bir projedir; Formula 1, FIA veya hiçbir takımla bağlantılı
  değildir. F1 ve ilgili markalar Formula One Licensing B.V.'ye aittir.
- **Modelin sınırları:** trafiği, kirli havayı, baskı altındaki sürücü farklarını ve
  pist bazlı geçiş zorluğunu modellemez. Aracın yarışını modeller, sürücünün değil.
  Sayıları tahmin değil, stratejik önsel olarak okuyun.

---

## Author

**Utku Mert Geçgel** — [@utkumertgecgel](https://github.com/utkumertgecgel)

Related project: [f1-telemetry-analyzer](https://github.com/utkumertgecgel/f1-telemetry-analyzer)
answers *where* time is lost on a lap; this one answers *when* to stop.

## License

MIT — see [LICENSE](LICENSE).
