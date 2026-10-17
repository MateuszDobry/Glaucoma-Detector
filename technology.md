# Glaucoma AI — Architektura i wybór technologii

**Dokument projektowy — wersja 1.0**

**Data:** 17 października 2026 r.  
**Status:** Architektura uzgodniona, implementacja planowana  
**Charakter projektu:** Aplikacja webowa / AI / Machine Learning / Computer Vision

---

## 1. Cel i założenia projektu

Celem projektu jest stworzenie aplikacji webowej umożliwiającej użytkownikowi przesłanie cyfrowego zdjęcia dna oka (*fundus image*), które następnie zostanie przetworzone przez istniejący pipeline uczenia maszynowego.

Pipeline wykorzystuje pięć wytrenowanych modeli AI odpowiedzialnych za lokalizację struktur anatomicznych, segmentację obrazu oraz klasyfikację pod kątem jaskry.

Aplikacja ma prezentować wyniki w przystępnej formie graficznej, bez konieczności korzystania z Google Colab, Jupyter Notebook czy uruchamiania kodu Pythona.

### Założenia funkcjonalne

- Przesłanie zdjęcia dna oka w formacie JPG, JPEG lub PNG.
- Uruchomienie pełnego pipeline'u AI.
- Prezentacja klasyfikacji Normal / Glaucoma.
- W przypadku wyniku Glaucoma — klasyfikacja Early / Advanced.
- Wyświetlenie prawdopodobieństw predykcji.
- Prezentacja wartości vCDR (vertical Cup-to-Disc Ratio).
- Wizualizacja segmentacji naczyń krwionośnych, tarczy i zagłębienia nerwu wzrokowego.
- Wizualizacja Grad-CAM, pokazująca obszary wpływające na predykcję modelu.
- Obsługa błędów związanych z niepoprawnym obrazem lub nieudaną inferencją.

### Założenia pozafunkcjonalne

Aplikacja będzie publicznie dostępna przez internet, ale przewidywana liczba użytkowników będzie niewielka — głównie autor projektu i kilka osób testujących.

Priorytetami są:

1. Niski koszt infrastruktury.
2. Możliwość wykonywania inferencji na GPU.
3. Prostota architektury i wdrożenia.
4. Ponowne wykorzystanie istniejącego kodu Python.
5. Czytelny, nowoczesny interfejs użytkownika.
6. Łatwość dalszej rozbudowy.
7. Minimalna liczba zewnętrznych usług.

Projekt będzie rozwijany jako demonstrator technologiczny i badawczy, nie jako certyfikowany system diagnostyczny.

---

## 2. Wybrany stack technologiczny

| Obszar | Wybrana technologia |
|---|---|
| Frontend | React |
| Język frontendowy | TypeScript |
| Build tool | Vite |
| Stylowanie | Tailwind CSS |
| Komponenty UI | shadcn/ui |
| Hosting frontendu | Vercel |
| Backend | Python 3 + FastAPI |
| Hosting backendu | Modal |
| Framework ML | PyTorch |
| Computer Vision | OpenCV, Ultralytics YOLO |
| Segmentacja | segmentation-models-pytorch |
| Inferencja | Modal GPU — NVIDIA T4 |
| Przechowywanie modeli | Modal Volume |
| Konteneryzacja | Obraz środowiska Modal |
| Komunikacja | HTTPS / REST API |
| Format odpowiedzi | JSON + obrazy wynikowe |
| Repozytorium | GitHub |
| Baza danych | Brak w MVP |
| Autoryzacja | Brak w MVP |

### Uzasadnienie ogólne

Architektura oddziela warstwę prezentacji od warstwy obliczeniowej.

Frontend odpowiada wyłącznie za interakcję z użytkownikiem, przesyłanie obrazu oraz wyświetlanie wyników.

Backend odpowiada za obsługę żądań HTTP, walidację danych, uruchamianie pipeline'u i zwracanie odpowiedzi.

Cała infrastruktura może działać na dwóch platformach: Vercel i Modal. Nie przewidujemy utrzymywania własnego VPS ani dodatkowego serwera aplikacyjnego.

---

## 3. Frontend — React, TypeScript i Vite

**Decyzja:** React + TypeScript + Vite.

React został wybrany jako framework do budowania interaktywnego interfejsu użytkownika.

### Dlaczego React?

React dobrze nadaje się do budowania aplikacji z dynamicznie zmieniającym się stanem. W naszym przypadku interfejs będzie przechodził przez kilka etapów:

- Oczekiwanie na przesłanie zdjęcia.
- Podgląd wybranego zdjęcia.
- Przetwarzanie i oczekiwanie na wyniki.
- Prezentacja wyników analizy.
- Obsługa błędów.

Komponentowa architektura Reacta pozwoli oddzielić formularz uploadu, ekran ładowania, karty predykcji oraz wizualizacje segmentacji.

### Dlaczego TypeScript?

TypeScript zapewnia statyczne typowanie i pozwala zdefiniować strukturę odpowiedzi API.

Przykładowo obiekt wyniku będzie posiadał określone pola: klasyfikację, prawdopodobieństwa, vCDR oraz obrazy wynikowe.

Typowanie ograniczy liczbę błędów występujących podczas komunikacji frontendu z backendem.

### Dlaczego Vite?

Vite zapewnia szybkie uruchamianie środowiska deweloperskiego i prosty proces budowania aplikacji.

Dla naszego projektu nie są niezbędne funkcje typowe dla Next.js, takie jak server-side rendering czy rozbudowany system tras serwerowych. Aplikacja może działać jako klasyczne SPA (*Single Page Application*).

### Tailwind CSS i shadcn/ui

Tailwind umożliwi szybkie tworzenie responsywnych widoków, a shadcn/ui dostarczy gotowe i modyfikowalne komponenty, np. karty, przyciski, dialogi i paski postępu.

**Wniosek:** React, TypeScript i Vite zapewniają wystarczające możliwości bez wprowadzania niepotrzebnej złożoności.

---

## 4. Hosting frontendu — Vercel

**Decyzja:** Hosting aplikacji React na Vercel.

Vercel został wybrany ze względu na prosty deployment aplikacji frontendowych oraz integrację z GitHub.

### Argumentacja

- Automatyczny deployment po zmianach w repozytorium.
- Obsługa aplikacji zbudowanych za pomocą Vite.
- Automatyczne certyfikaty HTTPS.
- Możliwość podłączenia własnej domeny.
- Obsługa zmiennych środowiskowych.
- Preview deployments do testowania zmian.
- Brak potrzeby zarządzania serwerem WWW.

Frontend będzie komunikował się z publicznym adresem API udostępnionym przez Modal.

Vercel nie będzie wykonywał inferencji ani przechowywał modeli AI.

---

## 5. Backend — Python i FastAPI

**Decyzja:** Python 3 + FastAPI.

Jest to jeden z najważniejszych wyborów architektonicznych.

Istniejący pipeline został zaimplementowany w Pythonie i wykorzystuje biblioteki ML działające natywnie w tym ekosystemie.

### Dlaczego Python?

Wybór Pythona pozwala wykorzystać znaczną część istniejącego rozwiązania bez przepisywania implementacji modeli na inny język.

Możemy zachować:

- PyTorch i istniejące definicje architektur.
- Wczytywanie checkpointów `.pth` i `.pt`.
- Przetwarzanie obrazów w OpenCV.
- Segmentację struktur anatomicznych.
- Klasyfikację i grading.
- Mechanizm Grad-CAM.

Rozważanie Node.js lub NestJS jako głównego backendu nie przyniosłoby istotnej korzyści. Modele nadal wymagałyby środowiska Python, co wprowadziłoby dodatkową usługę i komunikację między dwoma backendami.

### Dlaczego FastAPI?

FastAPI dobrze nadaje się do udostępniania modeli ML przez API HTTP.

Jego najważniejsze zalety w tym projekcie to:

- Natywna obsługa Pythona.
- Możliwość odbierania plików za pomocą `UploadFile`.
- Walidacja danych z wykorzystaniem Pydantic.
- Automatyczna dokumentacja OpenAPI / Swagger UI.
- Obsługa odpowiedzi JSON.
- Prosta integracja z funkcjami inferencyjnymi Modal.
- Możliwość rozbudowy o kolejne endpointy.

### Planowane endpointy

`GET /health` — sprawdzenie, czy API jest dostępne.

`POST /analyze` — przyjęcie zdjęcia i uruchomienie analizy.

W początkowej wersji wystarczy jeden główny endpoint inferencyjny.

Backend nie będzie zarządzał użytkownikami, sesjami ani historią analiz.

---

## 6. Hosting backendu i GPU — Modal

**Decyzja:** Cały backend hostowany na Modal, bez Railway.

Modal umożliwia uruchamianie kodu Python w kontenerach i korzystanie z GPU bez utrzymywania stale aktywnej maszyny wirtualnej.

### Dlaczego Modal?

Pipeline wykorzystuje pięć modeli AI, a niektóre operacje mogą być kosztowne obliczeniowo.

Korzystanie z GPU pozwala znacząco przyspieszyć wiele operacji wykonywanych przez PyTorch.

Najważniejsze argumenty za Modal to:

- Dostęp do GPU NVIDIA.
- Rozliczanie za wykorzystane zasoby.
- Automatyczne uruchamianie i wyłączanie kontenerów.
- Skalowanie liczby instancji.
- Możliwość udostępnienia FastAPI przez HTTP.
- Obsługa trwałych przestrzeni danych — Modal Volumes.
- Brak konieczności administrowania własnym serwerem GPU.
- Natywna integracja z Pythonem.

### Dlaczego nie Railway?

Railway nadal pozostaje dobrą platformą do klasycznych backendów i usług kontenerowych, jednak nie oferuje natywnych instancji GPU.

Uruchamianie całego pipeline'u na CPU mogłoby prowadzić do długiego czasu przetwarzania zdjęć.

Wykorzystanie Railway wyłącznie jako pośrednika między frontendem a Modal zwiększałoby liczbę usług, koszt i stopień złożoności projektu.

Dlatego rezygnujemy z Railway w aktualnej architekturze.

### Wybór GPU

Na początek planujemy NVIDIA T4 z 16 GB VRAM.

GPU T4 stanowi kompromis między ceną a wydajnością.

Dokładny wybór zostanie ostatecznie potwierdzony po zmierzeniu zużycia VRAM i czasu inferencji dla wszystkich pięciu modeli.

### Skalowanie

Przyjmujemy:

- Minimalna liczba kontenerów GPU: 0.
- Maksymalna liczba kontenerów GPU: 1.
- Modele ładowane raz na start kontenera.
- Możliwość wyłączenia kontenera po okresie bezczynności.

Dzięki temu w okresach, gdy nikt nie korzysta z aplikacji, nie będzie działać aktywny kontener GPU generujący koszty obliczeń.

Wadą takiego rozwiązania jest *cold start* — pierwsza analiza po okresie bezczynności może potrwać dłużej ze względu na uruchomienie środowiska i wczytanie modeli.

---

## 7. Modele AI i ich rola

Pipeline wykorzystuje pięć plików modeli.

| Model | Zadanie |
|---|---|
| `yolo-roi-v1.pt` | Lokalizacja obszaru zainteresowania ROI |
| `vessel_segmentation_model.pth` | Segmentacja naczyń krwionośnych |
| `segmentation_model_on_ORIGA.pth` | Segmentacja tarczy i zagłębienia, wyznaczanie vCDR |
| `glaucoma_detection.pth` | Screening: Normal / Glaucoma |
| `glaucoma_grading.pth` | Grading: Early / Advanced |

System najpierw przygotowuje obraz i identyfikuje odpowiednie struktury, następnie wykonuje klasyfikację jaskry.

Drugi etap klasyfikacji wykonywany jest w przypadku predykcji Glaucoma.

Przetwarzanie i wizualizacje pochodzą z istniejącego notebooka `e2e.ipynb`.

### Kluczowe założenie implementacyjne

Nie zamierzamy trenować modeli od nowa.

Celem jest przeniesienie istniejącego pipeline'u z notebooka Jupyter do produkcyjnej struktury kodu Python, a następnie opakowanie go w REST API.

Kluczowe będzie zachowanie dokładnie takiego samego preprocessingu, kolejności etapów, architektur modeli i interpretacji wyników jak w działającym notebooku.

---

## 8. Przechowywanie modeli — Modal Volume

**Decyzja:** Trwałe przechowywanie modeli w Modal Volume.

Utworzymy prywatny Volume o nazwie `glaucoma-models`.

Jednorazowo prześlemy do niego wszystkie pięć plików modeli.

W kontenerze inferencyjnym Volume zostanie zamontowany jako:

`/models`

Przykładowe lokalizacje:

`/models/glaucoma_detection.pth`

`/models/glaucoma_grading.pth`

`/models/vessel_segmentation_model.pth`

`/models/segmentation_model_on_ORIGA.pth`

`/models/yolo-roi-v1.pt`

### Dlaczego Modal Volume?

- Modele pozostają dostępne po wyłączeniu kontenera.
- Nie trzeba pobierać ich z Google Drive przy każdym uruchomieniu.
- Nie obciążamy repozytorium GitHub dużymi plikami binarnymi.
- Możemy aktualizować modele niezależnie od kodu.
- Modele nie są dostępne publicznie przez frontend.
- Nie potrzebujemy dodatkowego dostawcy storage.

### Cykl życia modeli

1. Pliki są przechowywane na Modal Volume.
2. Modal uruchamia kontener GPU.
3. Volume zostaje podłączony do kontenera.
4. PyTorch odczytuje pliki i ładuje modele do RAM/VRAM.
5. Pipeline obsługuje żądania użytkowników.
6. Kontener może zostać wyłączony po okresie bezczynności.
7. Modele nadal pozostają w Volume.

W ten sposób rozdzielamy trwałe przechowywanie danych od tymczasowego wykonywania obliczeń.

---

## 9. Komunikacja frontend–backend

**Decyzja:** REST API przez HTTPS.

Frontend wyśle żądanie `POST /analyze` z obrazem w formacie `multipart/form-data`.

Backend będzie odpowiedzialny za:

- Weryfikację przesłanego pliku.
- Odczyt i przygotowanie obrazu.
- Wywołanie pipeline'u AI.
- Zebranie wartości liczbowych i klasyfikacji.
- Wygenerowanie grafik wynikowych.
- Zwrócenie odpowiedzi w ustrukturyzowanym formacie.

### Format odpowiedzi

Planujemy JSON zawierający:

- Końcową klasyfikację.
- Prawdopodobieństwa predykcji.
- Wartość vCDR.
- Informacje o analizie.
- Obrazy segmentacji i Grad-CAM.

Docelowo dane obrazowe mogą być zwracane jako Base64 lub jako oddzielne zasoby przez API. Konkretny format ustalimy podczas implementacji, biorąc pod uwagę wielkość odpowiedzi.

Frontend nie będzie analizował obrazów samodzielnie ani uruchamiał modeli PyTorch w przeglądarce.

### Sposób prezentacji

Interfejs otrzyma obiekt wyniku i wyświetli go w formie uporządkowanego raportu.

Planujemy:

- Podsumowanie klasyfikacji.
- Wartości prawdopodobieństw.
- Wartość vCDR.
- Obraz oryginalny.
- Wizualizacje ROI i segmentacji.
- Mapę Grad-CAM.
- Krótkie wyjaśnienia poszczególnych metryk.

Wyniki mają być zrozumiałe również dla osoby, która nie zna technicznych szczegółów pipeline'u.

---

## 10. Baza danych — świadoma rezygnacja na etapie MVP

Nie planujemy wdrażania PostgreSQL, MySQL ani innej relacyjnej bazy danych.

Powód jest prosty: obecny zakres funkcjonalny nie wymaga trwałego przechowywania informacji o użytkownikach lub analizach.

Nie wdrażamy:

- Systemu kont użytkowników.
- Historii analiz.
- Panelu administracyjnego.
- Zapisywania wyników na stałe.
- Mechanizmu płatności.

Brak bazy danych upraszcza development, deployment i utrzymanie infrastruktury.

Jeżeli w przyszłości pojawi się potrzeba przechowywania historii analiz lub zarządzania użytkownikami, bazę danych będzie można dodać jako osobny komponent.

---

## 11. Bezpieczeństwo i prywatność

Aplikacja będzie publicznie dostępna, ale zakładamy niewielki ruch.

Dlatego przyjmujemy lekkie zabezpieczenia, odpowiednie do pierwszej wersji demonstracyjnej.

### Zabezpieczenia w MVP

- Walidacja formatów i rzeczywistej zawartości zdjęć.
- Limit wielkości przesyłanych plików, początkowo 10 MB.
- Kontrola wymiarów obrazu i bezpieczne dekodowanie.
- Obsługa błędów i limit czasu analizy.
- Konfiguracja CORS dla domeny frontendowej.
- Ograniczenie liczby uruchamianych kontenerów GPU.
- Monitorowanie zużycia kredytów Modal.
- Konfiguracja budżetu i alertów kosztowych.
- Usuwanie tymczasowych plików po zakończeniu analizy.
- Brak przechowywania zdjęć w logach.

CORS służy do kontroli dostępu przeglądarek do odpowiedzi API; nie jest mechanizmem blokującym wszystkie zewnętrzne wywołania API.

### Z czego rezygnujemy?

Na pierwszym etapie nie wdrażamy logowania, CAPTCHA, Redis ani rozbudowanego rate limitingu.

Jest to świadoma decyzja wynikająca z przewidywanej skali projektu.

Należy jednak pamiętać, że publiczne API może zostać wywołane także przez automatyczne skrypty. Jeśli pojawią się nadużycia, dołożymy ograniczenia.

### Szczególna kwestia danych medycznych

Zdjęcia dna oka mogą stanowić dane dotyczące zdrowia. Przed publicznym wdrożeniem z rzeczywistymi danymi pacjentów konieczne jest ustalenie zasad ich przetwarzania, odpowiedniej podstawy prawnej i obowiązków wynikających z RODO.

Aplikacja ma być przedstawiana jako eksperymentalny demonstrator AI, a wyniki nie mogą być traktowane jako samodzielna diagnoza. Należy także ocenić, czy zamierzone przeznaczenie rozwiązania może powodować zastosowanie wymagań dotyczących oprogramowania medycznego.

---

## 12. Koszty utrzymania

### Vercel

Na początek zakładamy korzystanie z darmowej infrastruktury dla frontendu, z uwzględnieniem warunków wybranego planu Vercel.

### Modal

Plan Starter przedstawiony w aktualnym cenniku obejmuje 30 USD miesięcznych kredytów obliczeniowych.

Nie oznacza to stałego limitu liczby analiz. Koszt będzie zależał od:

- Wybranego GPU.
- Czasu przetwarzania pojedynczego zdjęcia.
- Czasu uruchamiania kontenera.
- Liczby żądań.
- Zużycia CPU i RAM.
- Czasu pozostawania kontenera w stanie gotowości.

Przy niewielkiej liczbie użytkowników oczekujemy, że darmowe kredyty mogą wystarczyć do utrzymania demonstratora.

Nie jest to jednak gwarantowane przed przeprowadzeniem testów wydajnościowych.

### Optymalizacja kosztów

Podstawowa strategia polega na:

1. Utrzymywaniu minimalnej liczby kontenerów na poziomie zero.
2. Ładowaniu modeli raz na uruchomienie kontenera.
3. Ograniczeniu maksymalnej liczby instancji GPU.
4. Skróceniu niepotrzebnego czasu bezczynności GPU.
5. Monitorowaniu czasu inferencji oraz naliczanych kosztów.

Budżet Modal skonfigurujemy tak, aby ograniczyć ryzyko nieprzewidzianych opłat.

---

## 13. Struktura repozytorium

Proponujemy jedno repozytorium GitHub zawierające frontend, backend i konfigurację Modal.

Przykładowa struktura:

```text
glaucoma-ai/
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   └── types/
│   ├── package.json
│   └── vite.config.ts
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── pipeline/
│   │   ├── models/
│   │   ├── schemas/
│   │   └── services/
│   ├── modal_app.py
│   ├── requirements.txt
│   └── tests/
│
├── README.md
└── .gitignore
```

Folder `backend/app/models/` będzie przechowywał kod definiujący architektury modeli i funkcje ładowania wag, nie pliki checkpointów.

Same checkpointy będą przechowywane w Modal Volume.

Takie rozdzielenie ułatwia testowanie, aktualizowanie modeli i utrzymywanie porządku w repozytorium.

---

## 14. Etapy realizacji

### Etap 1 — Refaktoryzacja istniejącego pipeline'u

Przeniesienie kodu z `e2e.ipynb` do zwykłych modułów Pythona.

Oddzielenie:

- Ładowania modeli.
- Preprocessingu.
- Segmentacji.
- Klasyfikacji.
- Wizualizacji.
- Zwracania wyników.

Weryfikacja, czy wyniki nowej implementacji są zgodne z wynikami oryginalnego notebooka.

### Etap 2 — FastAPI lokalnie

Implementacja REST API z endpointem `POST /analyze`.

Testowanie poprzez Swagger UI.

Celem będzie przesłanie pojedynczego zdjęcia i otrzymanie prawidłowej odpowiedzi JSON.

### Etap 3 — Integracja z Modal

Utworzenie Modal Volume i przesłanie pięciu checkpointów.

Konfiguracja środowiska Python, bibliotek oraz GPU NVIDIA T4.

Wdrożenie endpointu HTTP i funkcji inferencyjnej.

Testy czasu uruchomienia, VRAM, RAM oraz rzeczywistych kosztów.

### Etap 4 — Frontend React

Budowa interfejsu z wykorzystaniem React, TypeScript, Tailwind i shadcn/ui.

Integracja z REST API oraz przygotowanie komponentów do wyświetlania wyników.

### Etap 5 — Deployment

Publikacja frontendu na Vercel.

Połączenie go z publicznym endpointem Modal.

Konfiguracja zmiennych środowiskowych, CORS i obsługi błędów.

### Etap 6 — Testowanie i optymalizacja

Testy zdjęć o różnych rozdzielczościach, nieprawidłowych plików oraz równoczesnych żądań.

Analiza cold startów, czasu inferencji i zużycia kredytów.

Dopiero po tych pomiarach ewentualna zmiana konfiguracji GPU, skalowania lub sposobu zwracania rezultatów.

---

## 15. Podsumowanie decyzji architektonicznych

| Decyzja | Główne uzasadnienie |
|---|---|
| React + TypeScript | Interaktywny, typowany frontend |
| Vite | Prostota i szybki development |
| Tailwind + shadcn/ui | Sprawne tworzenie spójnego UI |
| Vercel | Prosty hosting i integracja z GitHub |
| Python | Zgodność z istniejącym pipeline'em |
| FastAPI | Lekki interfejs REST do obsługi modeli |
| Modal | GPU na żądanie i skalowanie do zera |
| NVIDIA T4 | Kompromis kosztów i wydajności |
| Modal Volume | Trwałe, prywatne przechowywanie checkpointów |
| Bez Railway | Brak potrzeby dodatkowego serwera |
| Bez bazy danych | Brak trwałych danych w zakresie MVP |
| Bez logowania | Minimalna złożoność aplikacji |
| REST API | Prosta, czytelna komunikacja |
| GitHub | Wersjonowanie i organizacja projektu |

## 16. Konkluzja

Przyjęta architektura jest dostosowana do projektu demonstracyjnego wykorzystującego modele uczenia maszynowego do analizy zdjęć dna oka.

Najważniejszą decyzją jest rozdzielenie lekkiego frontendu hostowanego na Vercel od backendu inferencyjnego uruchamianego na Modal.

Takie rozwiązanie pozwala korzystać z wydajności GPU bez konieczności utrzymywania własnej infrastruktury sprzętowej.

Zastosowanie Pythona i FastAPI umożliwia wykorzystanie istniejącego pipeline'u, natomiast Modal Volume zapewnia trwałe przechowywanie wag modeli niezależnie od cyklu życia kontenerów.

Architektura celowo pomija elementy niewymagane w pierwszej wersji, takie jak konta użytkowników, baza danych, kolejki zadań czy dodatkowy backend na Railway.

**Ostatecznie projekt opiera się na dwóch platformach hostingowych — Vercel i Modal — oraz jednym repozytorium GitHub, z naciskiem na prostotę, kontrolę kosztów i możliwość przyszłej rozbudowy.**

Wszystkie wybory dotyczące konkretnej konfiguracji GPU, limitów czasowych i współbieżności pozostają do potwierdzenia podczas testów działającego pipeline'u.