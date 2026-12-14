# SADA – Adaptarea frecvenței curselor de transport public

Proiectul simulează modul în care se poate ajusta numărul de curse de pe fiecare linie atunci când cererea de transport se schimbă. Simularea pornește de la un orar de referință (S0), construit din date GTFS, și folosește cererea estimată de pasageri și capacitatea vehiculelor.

Cele trei strategii de alocare a curselor sunt:

- **Orarul fix (S0)** – reprezintă varianta de referință, în care numărul de curse de pe liniile active rămâne neschimbat, indiferent de variațiile cererii.
- **Regula simplă** – identifică liniile suprautilizate (încărcare peste 85%) și subutilizate (încărcare sub 30%) și realizează cel mult o realocare de curse pe interval, respectând bugetul de ore-vehicul.
- **Algoritmul genetic (GA)** – caută simultan o alocare a curselor pentru toate liniile active, urmărind reducerea numărului de pasageri care depășesc capacitatea disponibilă și a timpului mediu de așteptare, în limita bugetului de ore-vehicul.

Ambele strategii adaptive utilizează bucla **MAPE-K** (Monitor, Analyze, Plan, Execute, Knowledge), prin care sistemul monitorizează și analizează starea rețelei la fiecare 15 minute și decide dacă este necesară realocarea curselor.

Pentru evaluarea și compararea celor trei strategii de alocare a curselor, am utilizat următorii patru indicatori de performanță:

| Indicator | Descriere |
|---|---|
| Curse supraaglomerate (%) | Procentul curselor în care încărcarea depășește 100%. |
| Timp mediu de așteptare (min) | Timpul mediu estimat de așteptare al pasagerilor. |
| Ore-vehicul consumate (h) | Timpul total de operare, inclusiv timpul de deplasare fără pasageri între linii (deadhead). |
| Acoperirea populației (%) | Procentul populației aflate la cel mult 400 m de o stație deservită la intervale de maximum 20 de minute. |

Indicatorii sunt calculați pentru fiecare rulare și salvați în `results/results.csv`. Experimentele includ 3 strategii de alocare × 3 scenarii de simulare × 20 de rulări pentru fiecare combinație, rezultând un total de **180 de rulări**, fiecare reprezentată printr-un rând în fișierul de rezultate.

Cele trei scenarii analizate sunt:

- **Scenariul normal (`s0_normal`)** – sistemul funcționează în condiții normale, fără perturbări explicite, cererea de transport variind conform modelului de cerere.
- **Închiderea unei linii (`inchidere_linie`)** – începând cu ora 07:30, linia 9 este închisă, iar pasagerii acesteia sunt redistribuiți către celelalte linii în funcție de numărul de stații comune.
- **Creșterea cererii într-o zonă (`cerere_zona_20`)** – începând cu ora 07:45, cererea de transport crește cu 20% pe liniile care deservesc zona Complexului Studențesc.

## 1. Instalarea și activarea mediului virtual la prima utilizare

Mediul virtual al proiectului folosește **Python 3.14.10**.

Deschide directorul principal al proiectului în IDE-ul folosit. În terminalul integrat, rulează scriptul de instalare, apoi activează mediul virtual.

```
powershell -ExecutionPolicy Bypass -File setup\setup.ps1
.\.venv\Scripts\Activate.ps1
```

Pentru a seta codarea UTF-8 în sesiunea curentă și a verifica instalarea, poți rula următoarele comenzi.

```
$env:PYTHONUTF8 = "1"
python scripts/check_env.py
```

La următoarele rulări, pornește direct de la secțiunea 2 în terminalul configurat să activeze automat mediul `.venv`.

## 2. Reproducerea rezultatelor cu o singură comandă

Pentru a reproduce rezultatele din raport, rulează următoarea comandă din directorul principal al proiectului, în terminalul integrat al IDE-ului.

```
python .\scripts\run_alg.py
```

Orarul de referință și datele de simulare trebuie să fie disponibile la căile indicate în `config/default.yaml`. Acest fișier stabilește liniile analizate, scenariile, pragurile de adaptare și parametrii algoritmului genetic.

Pentru a include în simulare timpul de deplasare fără pasageri între două linii (deadhead), se setează parametrul `enabled` la `true` în secțiunea `controller.deadhead` din fișierul `config/default.yaml`.

Scriptul `run_alg.py` execută automat cele cinci etape, în ordine.

1. **Rularea experimentelor** — `run_all.py` simulează scenariile configurate și salvează rezultatele în `results/results.csv`.
2. **Generarea graficelor și a tabelului statistic** — `make_figures.py` salvează statisticile în [summary_full.csv](results/tables/summary_full.csv) și generează patru grafice de tip boxplot, câte unul pentru fiecare indicator de performanță.
3. **Analiza statistică** — `report_numbers.py` compară fiecare strategie adaptivă cu orarul de referință și salvează diferențele procentuale, rezultatele testelor statistice și concluziile în [comparisons.md](results/tables/comparisons.md).
4. **Vizualizarea adaptării** — `figures_heatmap.py` generează trei hărți termice ale încărcării liniilor, un grafic al intervalelor dintre curse, două grafice ale evoluției în timp a încărcării, a numărului de curse și a consumului de ore-vehicul și o hartă a acoperirii populației.
5. **Demonstrarea prototipului** — `demo_prototip.py` arată cum se modifică planul de curse pe parcursul a opt intervale de timp.

Dacă un script se încheie cu o eroare, `run_alg.py` oprește execuția și afișează numele scriptului și codul de eroare.

## 3. Verificarea etapelor M3, M4 și M5

Verificările se rulează separat de comanda de reproducere.
Fiecare comandă verifică cerințele etapei respective, definite în `milestones/checks.yaml`, și semnalează elementele lipsă.

```
python scripts/milestone_check.py M3
python scripts/milestone_check.py M4
python scripts/milestone_check.py M5
```


## 4. Contribuțiile noastre

Pornind de la kitul inițial, am dezvoltat și evaluat un sistem care adaptează frecvența curselor de transport public în funcție de cerere și de resursele disponibile.

### Fișiere create

- [load.py](src/sada/p4/load.py) – am calculat gradul de încărcare al fiecărei linii pe intervale de timp și am identificat liniile supraîncărcate sau slab utilizate.
- [deadhead.py](src/sada/p4/deadhead.py) – am estimat timpul necesar deplasării unui autobuz fără pasageri între două linii.
- [figures_heatmap.py](scripts/figures_heatmap.py) – am generat hărți de căldură și grafice pentru a urmări evoluția încărcării liniilor și deciziile de adaptare.
- [run_alg.py](scripts/run_alg.py) – am automatizat rularea experimentelor, generarea graficelor, analiza statistică și demonstrația prototipului printr-o singură comandă.

### Fișiere completate

- [system.py](src/sada/p4/system.py) – am completat modelul stării sistemului și modul de gestionare a bugetului de ore-vehicul.
- [controller.py](src/sada/p4/controller.py) – am implementat bucla MAPE-K și mecanismele de adaptare a frecvenței curselor.
- [ga_alloc.py](src/sada/p4/ga_alloc.py) – am implementat algoritmul genetic pentru redistribuirea curselor între linii.
- [coverage.py](src/sada/p4/coverage.py) – am calculat acoperirea spațială a serviciului de transport.
- [experiments.py](src/sada/p4/experiments.py) – am completat logica de simulare și de evaluare a strategiilor de adaptare.
- [default.yaml](config/default.yaml) – am configurat cele 15 linii de transport analizate, scenariile de perturbare, variația cererii prin distribuția Poisson, sursele de date pentru acoperirea spațială și parametrii necesari estimării timpului de deplasare fără pasageri între linii (deadhead).
