# Mistral 5 Nano in Kapitsa

Experimenteller Text- und Bildpfad für das 95B-A7B-Modell im Format oQh v2 mit dem getesteten oQ2h-Gewichtslayout. Der Lader prüft Modellgeometrie, Schichtfolge, Datentypen und Tensorgrößen. Für die Inferenz genügen C++20 und Metal. Die Datei mit dem MTP-Kopf darf vorhanden sein. Standardmäßig generiert das Hauptmodell allein. Optional sind ein oder zwei MTP-Vorschläge pro Schritt möglich. Ein persistenter SSD-Präfixcache ist in diesem Pfad noch nicht verfügbar.

## Bilder

Mit den BF16-Gewichten für Pixtral und den Projektor verarbeitet der Server einzelne oder mehrere Bilder. Beim Start muss das Protokoll `images: Pixtral` enthalten. Die Gewichte werden erst beim ersten Bild geladen. Ein 28 × 28 Pixel großer Bildbereich belegt einen Token. Pro Zeile kommt ein Trennzeichen hinzu. Das Bildlimit des Servers beträgt standardmäßig 1,2 Megapixel, die längste Seite ist auf 1.540 Pixel beschränkt.

Für `/v1/responses` enthält die Nutzernachricht einen Eintrag vom Typ `input_image` mit `image_url` und einen Eintrag vom Typ `input_text`. Die Tests prüfen unterschiedliche Bildinhalte, die Reihenfolge mehrerer Bilder und die Wiederverwendung desselben Bildes. Die Bildverarbeitung unterstützt keine Videos.

## Kernel-Auswahl

Die Mistral-Kernel sind in einer eigenen Metal-Bibliothek enthalten. Kapitsa kompiliert sie beim Laden des Modells. Das Standardprofil `precise` behält die bisherigen konservativen Einstellungen. `--profile fast` wählt für Nano die gruppierten Experten, vier Attention-Köpfe beim Prompt Processing, den vorgepackten Index, 128 Teilbereiche für kurze Abfragen und gepaarte Attention bei der Generierung. Die Standardblockgröße in diesem Profil beträgt 2.048 Tokens. Die unten aufgeführten Messparameter mit 8.192 Tokens benötigen mehr Arbeitsspeicher. Geänderte Summationsreihenfolgen können die Ausgabe beeinflussen.

```sh
build/kapitsa serve --private --local --profile fast --model "$MODEL" --context 524288
```

Die Kernel-Schalter in `KernelPolicy` werden beim Laden gelesen. Der Wert `0` schaltet die jeweilige Optimierung ab. MTP und der gekoppelte Sampler bleiben unabhängig vom Profil explizite Einstellungen. Für den direkten Vergleich mit dem ausführlichen Profil unten genügen für die Kernel `KAPITSA_PROFILE=fast NI_M5_CHUNK=8192`. Die Parameter für Sampling, MTP und die Blockaufteilung zusätzlich wie im Vergleichslauf setzen.

## Lokaler Test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6 --target kapitsa mistral5_check mistral5_protocol_test mistral5_run mistral5_matrix mistral5_policy_test logit_dump
build/mistral5_policy_test precise
build/mistral5_policy_test fast
build/mistral5_check "$MODEL" --inspect
build/mistral5_protocol_test "$MODEL"
MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1 build/mistral5_check "$MODEL" --short
build/logit_dump "$MODEL" out-precise --paths step --windows 2 --rows 8
KAPITSA_PROFILE=fast build/logit_dump "$MODEL" out-fast --paths step --windows 2 --rows 8
python3 tools/logit_compare.py out-precise out-fast --no-gate
build/mistral5_matrix --experts
build/mistral5_matrix --arithmetic
build/kapitsa serve --private --local --model "$MODEL" --context 524288
```

Der Logit-Vergleich umfasst den letzten Prompt-Schritt und die serielle Generierung mit vorgegebenen Eingabetokens. Er ist eine Diagnose. Für eine Freigabe fehlt noch eine separat ermittelte Rauschgrenze für diese Modellklasse. Die Verifikation der MTP-Schritte erfolgt getrennt.

Die Kontextgrenze umfasst Eingabe und Ausgabe. Acht Attention-Schichten halten je Position 640 BF16-Werte. Bei voller Belegung sind das 5 GiB pro Sequenz zuzüglich rekurrenter Zustände, Arbeitsbereiche und Gewichte. Die verfügbare Speichermenge begrenzt die gleichzeitige Nutzung. Ein konfiguriertes Limit belegt noch keine erfolgreiche Inferenz über diese Länge.

## Native MTP-Verifikation

| Servereinstellung | Vorschläge | Gemeinsam geprüfte Positionen | Speicher für Rücknahme pro Modell |
|---|---:|---:|---:|
| Variable weggelassen | 0 | 1 | 0 MiB |
| `NI_M5_MTP=1` | 1 | 2 | rund 30 MiB |
| `NI_M5_MTP=2` | 2 | 3 | rund 60 MiB |
| `NI_M5_MTP=tree` | 1–2 | 2–3 | rund 60 MiB |
| `NI_M5_MTP=tree-history` | 1–2 | 2–3 | rund 60 MiB |

Alle MTP-Varianten verwenden denselben Vorhersagekopf mit einer Sparse-MQA-Schicht, 8-Bit-Projektionen und MXFP4-Experten. Der Lader prüft das unterstützte Layout vor der Inferenz. Der zusätzliche KV-Speicher pro Slot wächst bei aktivem MTP um 1.280 Byte je reservierter Position, bis zu 640 MiB bei 524.288 Tokens.

Der Kopf schlägt den wahrscheinlichsten Folgetoken vor. Bei Tiefe zwei berechnet er aus seinem normalisierten Ausgang und dem ersten Vorschlag den zweiten Vorschlag. Das Hauptmodell prüft die Positionen gemeinsam. Es verwendet das vollständige Vokabular und dieselben positionsabhängigen Zufallsziehungen wie im seriellen Pfad. Es übernimmt die längste übereinstimmende Folge und den anschließenden eigenen Token. Bei Ablehnung stellt der Decoder den Zustand der Faltung und der Rekurrenz nach der ersten oder zweiten Position wieder her. Nicht verwendete KV-Zeilen werden beim nächsten Schritt überschrieben. Nahe der Ausgabegrenze sinkt die Zahl der Vorschläge entsprechend der verbleibenden Tokenzahl.

Mit `NI_M5_MTP=2 NI_M5_CONFIDENCE=80` erzeugt der Kopf den zweiten Vorschlag nur, wenn der erste Kandidat in seiner eigenen Softmax-Verteilung mindestens 80 Prozent erreicht und kein Endtoken ist. Diese Wahrscheinlichkeit ist keine gemessene Trefferquote. Der Wert wird vor dem zweiten Vorschlag von der GPU abgefragt. Diese Synchronisation kostet Zeit. Ohne Schwellenwert entfällt sie. Die gemeinsame Verifikation zieht pro Position einen eigenen Token mit dem jeweiligen Zufallsschritt.

`NI_M5_HISTORY` begrenzt die vorbereiteten Positionen des Vorhersagekopfs auf den letzten neu berechneten Prompt-Block. Der Server verwendet standardmäßig bis zu 128 Vorgängerpositionen. Die übrigen Positionen bleiben im Hauptmodell verfügbar. Bei einer neuen Anfrage beginnt der Verlauf des Vorhersagekopfs von vorn, auch nach einem Präfixtreffer. Anfragen mit Grammatik, aktiver Begrenzung der Denkphase oder weniger als drei erlaubten Ausgabetokens verwenden den seriellen Pfad.

### Gemeinsames Sampling

`NI_M5_RACE=1` verwendet bei positiver Temperatur, Top-k 0 und Top-p 1 die Gumbel-Max-Methode. Für jedes Paar aus Token-ID und Position entsteht aus dem Seed derselbe Zufallswert für den Vorschlag und die Zielziehung. Die linearen Vorschläge und das Hauptmodell können so auch beim Sampling denselben Token ziehen. Das Hauptmodell entscheidet weiterhin über das gesamte Vokabular nach Maskierung und Min-p-Filter. Bei der Verzweigung bleiben die Vorschläge die zwei höchstbewerteten Kandidaten. Andere Sampling-Einstellungen verwenden den bisherigen Sampler.

Der Wechsel der Sampling-Methode kann bei gleichem Seed eine andere Antwort ergeben. Vergleiche für Token-Identität erfordern denselben Sampler in beiden Läufen. Das Testprogramm prüft beim gemeinsamen Sampling auch die Zustände der linearen Varianten gegen serielle Schritte. Die Rangdiagnose ist in diesem Modus inaktiv.

`NI_M5_CANDIDATES=65536` berechnet für den MTP-Kopf nur die ersten 65.536 Vokabulareinträge. Zulässig sind 1.024 bis 262.144, standardmäßig alle. Außerhalb dieser Auswahl liegende Tokens kann das Hauptmodell weiterhin ziehen. Je nach Sprache und Aufgabe kann die Trefferquote sinken. Für den Vorschlagskopf ist ein separater Logit-Puffer von 1 MiB reserviert.

### Adaptiver KFlash-Baum

Für Nano gibt es einen spezialisierten Baum mit höchstens drei Zeilen. Die Anzeige nennt die Quelle `MTP tree` oder `MTP tree-history`. Beide Verfahren verwenden den eingebauten MTP-Kopf. Sie benötigen kein separates DFlash-Modell. Die gemeinsame KFlash-Statistik zählt auch Alternativen als geprüfte Zeilen. Der allgemeine Best-First-Algorithmus für größere Bäume kommt hier nicht zum Einsatz.

- `tree` berechnet die beiden besten Kandidaten und deren Softmax-Wahrscheinlichkeit auf der GPU. Ab 80 % für den ersten Kandidaten wird die Kette verlängert. Andernfalls wird ab 12 % für den zweiten Kandidaten verzweigt. In den übrigen Fällen bleibt es bei einem Vorschlag. Das Endtoken wird weder verlängert noch als zweite Alternative eingeplant. Die CPU wartet auf die Entscheidung vor der Verifikation. Die Schwellen sind experimentell und unabhängig von `NI_M5_CONFIDENCE`.
- `tree-history` wertet die letzten acht ersten Vorschläge pro Sitzung aus. Bei bis zu fünf Treffern genügt ein Vorschlag. Bei sechs Treffern werden die zwei besten Alternativen geprüft, ab sieben Treffern zwei aufeinanderfolgende Vorschläge. Jeder Aufruf startet mit leerer Trefferhistorie. Die Entscheidung verwendet das bereits vorliegende Verifikationsergebnis und braucht keinen zusätzlichen Synchronisationspunkt.

Die beiden Alternativen teilen sich den Zustand nach dem ausstehenden Token. Jede Alternative sieht in der Attention nur den gemeinsamen Präfix und den eigenen KV-Eintrag. Der Sampler verwendet für beide Alternativen denselben Zufallsschritt. Wenn der zweite Kandidat trifft, werden seine acht KV-Zeilen und sein verborgener Zustand an die logische Folgeposition kopiert und seine rekurrenten Zustände übernommen. Bei zwei Fehltreffern bleibt nur der Elternzustand erhalten. Eine Kette kann pro Durchlauf bis zu drei Token liefern, die Verzweigung bis zu zwei.

### Korrektheitsprüfung

Mit `NI_M5_CHECK_STATE=1` führt der direkte Testtreiber die akzeptierten Positionen seriell in einer zweiten Sequenz aus. Nach jedem Zyklus vergleicht er Token-IDs, Faltungszustand, GDP-Zustand und die neuen KV-Einträge des Hauptmodells bytegenau. Der Test unterdrückt die Geschwindigkeitsausgabe.

Mit `NI_M5_RANKS=1` zählt ausschließlich der direkte Testtreiber mit `--mtp`, wie häufig der erste gezogene Token des Hauptmodells auf Rang eins, zwei oder drei des ersten Vorschlags liegt. Ein Endtoken zählt als Zyklus ohne nutzbaren Treffer. Gleiche Werte bevorzugen die kleinere Token-ID. Der Test kopiert dafür pro Zyklus die ersten Draft-Logits und unterdrückt die Geschwindigkeitsausgabe. Für den geschätzten Spielraum eines zweiten Zweigs bei MTP1 die Treffer auf Rang zwei durch die Summe aus Zyklen und Treffern auf Rang eins teilen. Das ist eine lokale Schätzung. Zusätzliche Treffer verändern die Startpositionen der folgenden Zyklen.

Der direkte Testtreiber aktiviert MTP mit `--mtp` und wählt mit `NI_M5_MTP=2` zwei Vorschläge. Er verwendet ohne explizite Angabe den letzten Block. Für den Vergleich mit dem Server dieselben Matrixoptionen und dieselbe Historie setzen. Der Regressionstest führt die serielle Variante, MTP1, MTP2, MTP2 mit 80-Prozent-Schwelle und beide Baumvarianten in getrennten Prozessen aus und vergleicht die Token-IDs für drei synthetische Prompts bei Temperatur 1, Top-p 1, Top-k 0, Min-p 0,005 und Seed 311.

```sh
NI_M5_HISTORY=128 python3 tools/mistral5_mtp_test.py "$MODEL"
```

## Nullwerte untersuchen

`NI_M5_SPARSITY=1` aktiviert im Testtreiber GPU-Zähler. Die Felder 0/1 bezeichnen die gerouteten Experten, 2/3 die gemeinsamen Experten und 4/5 die dichten Feedforward-Schichten. Das erste Feld eines Paars erfasst die Eingangswerte der zweiten Projektion, das zweite die Werte nach der Hadamard-Transformation. Gezählt werden exakte Nullen, vollständig leere 128er-Blöcke und leere Zeilen. Beim transponierten Diagnosepfad entfällt die zweite Messung. Die zusätzlichen Dispatches beeinflussen die Laufzeit.

## Vergleich der Rechenwege

Jede Änderung der Umgebungsvariablen erfordert einen neuen Prozess. Zum Deaktivieren die Variable entfernen.

| Variable | Wirkung |
|---|---|
| `NI_M5_PACKED_T6=1` | Dichte T6-Gewichte bei jedem Produkt direkt dekodieren. Sonst werden sie beim Laden einmal in Bytes umgewandelt. |
| `NI_M5_MM64=1` | Bei 64 Eingabezeilen eine gemeinsame 64×64-Kachel für vier SIMD-Gruppen verwenden. |
| `NI_M5_TRANSPOSE=1` | Eingabe für vollständige 32er-Kacheln transponiert ablegen. |
| `NI_M5_K16=1` | 16 Spalten gemeinsam lesen. Die geänderte Summationsreihenfolge kann Rundungen beeinflussen. |
| `NI_M5_GROUPS=1` | 256 Prompt-Zeilen verarbeiten und aktive Expertengruppen auf der GPU zusammenstellen. |
| `NI_M5_CHUNK=1024` | Mit `NI_M5_GROUPS=1` alternativ 512, 1.024, 2.048, 4.096 oder 8.192 Prompt-Zeilen verarbeiten. Erhöht den temporären Speicherbedarf. |
| `NI_M5_PLAIN_MM=1` | Affine und BF16-Projektionen für vollständige Kacheln gemeinsam berechnen. |
| `NI_M5_GATHER=1` | Mit `NI_M5_GROUPS=1` je acht Expertenzuweisungen (alternativ Werte 16 oder 32) auf der Matrixeinheit zusammenfassen. Die Reduktionsreihenfolge ändert sich. |
| `NI_M5_TILE=1` | Mit STREAM und EXPAND die dichten Gewichte blockweise in SIMD-Reihenfolge umordnen. Der bestehende Arbeitsbereich genügt. Die gemeinsame Indexberechnung für acht Abfragen beginnt ab 2.048 Positionen. |
| `NI_M5_PLAIN24=1` | Bei expandierten FP32-Produkten ab 512 Ausgabespalten bis zu 24 Promptzeilen auf einmal berechnen. |
| `NI_M5_VOCAB=1` | Bei der Vokabularprojektion vier oder acht Ausgabezeilen zusammen berechnen. Eingangswerte und Reihenfolge der Summation je Ausgabe bleiben erhalten. |
| `NI_M5_HEADS=1` | Beim Prefill ab 32 Tokens teilen sich jeweils zwei Attention-Köpfe die Lesezugriffe auf dieselben Schlüssel und Werte. |
| `NI_M5_WIDE_FHT=1` | Mit `NI_M5_FHT` die Hadamard-Transformation bei 4.096 Spalten auf 512 Threads verteilen. Bei höchstens drei Eingabezeilen für 512 und 1.024 Spalten jeweils so viele Threads wie Spalten verwenden. |
| `NI_M5_AFFINE_BATCH=1` | Für die affine Projektion auf 18.432 Ausgaben teilen zwei oder drei Eingabezeilen die Gewichtslesezugriffe. BF16-Rundung bleibt aktiv. |
| `NI_M5_PACK_INDEX=1` | Mit `NI_M5_INDEX_TILE` die Indexschlüssel ab 512 Promptzeilen einmal je Attention-Schicht in die SIMD-Anordnung bringen. Nutzt den vorhandenen Faltungspuffer. Bei Platzmangel wird direkt aus dem KV-Cache gelesen. |
| `NI_M5_INDEX_VERIFY=1` | Matrixprodukte für eine bis drei Positionen nutzen, einschließlich serieller Generierung. Hat Vorrang vor `NI_M5_INDEX_SHORT`. Bei Verzweigungen wird jede Position mit ihrer eigenen kausalen Sicht berechnet. Die FP32-Reihenfolge unterscheidet sich von der Einzelabfrage ohne diesen Schalter. |
| `NI_M5_INDEX_SHORT=1` | Für lineare Verifikation von zwei oder drei Positionen den Indexschlüssel nur einmal laden. Verzweigte Pfade behalten die Einzelabfrage. |
| `NI_M5_INDEX_TILE=1` | Experimentell ab Position 16.384 bei vollständigen Blöcken. Acht Abfragen mit 16 Schlüsseln je Kachel. Andere FP32-Summenreihenfolge kann bei ähnlichen Werten die ausgewählten Positionen und die Ausgabe verändern. |
| `NI_M5_PIPELINE=1` | Bei kurzen Schritten nach drei Schichten und bei großen Prefill-Blöcken alle vier Schichten Arbeit an die GPU übergeben. Die restlichen Befehle kann die CPU während der Berechnung vorbereiten. |
| `NI_M5_STREAM=1` | Dichte T6-Produkte mit ganzzahligen Byte-Gewichten und halbgenauen Eingaben berechnen. Akkumulation in FP32, Vorrang vor den anderen T6-Matrixpfaden. |
| `NI_M5_EXPAND=1` | Eine affine oder BF16-Matrix temporär in FP32 auspacken und in 32×16-Kacheln verarbeiten. Reserviert zusätzlich 216 MiB. |
| `NI_M5_DUO=1` | Bei Gruppen mit 16 oder 32 Zuweisungen die Dekodierung auf zwei SIMD-Gruppen aufteilen. |
| `NI_M5_ALIGN=1` | Im Duo-Pfad das zweite Bitfenster vor der Dekodierung ausrichten. |
| `NI_M5_CENTER=1` | Im Duo-Pfad ausgerichtete ganzzahlige Gewichte um 126 verschieben. Die restlichen 0,35546875 werden über die Eingabesumme berücksichtigt. FP16-Operanden und FP32-Summen, Rundungsunterschiede möglich. |
| `NI_M5_RECUR=1` | Schlüssel und Gates einmal pro Kopf und Zeile vorberechnen und für alle 64 Werte verwenden. |
| `NI_M5_FHT=1` | Hadamard-Transformation in zwei SIMD-Schritten mit einer Transposition für Breiten 256, 512, 1.024 und 4.096. |
| `NI_M5_BFS=1` | BF16-Projektionen einzelner Tokens über acht SIMD-Gruppen aufteilen. Die Reihenfolge der Summation ändert sich. |
| `NI_M5_BUNDLE=1` | Bis zu vier Produkte desselben Experten gemeinsam berechnen. |
| `NI_M5_SERIAL_SELECT=1` | Auch lange Kontexte mit einer Gruppe je Abfrage durchsuchen. |
| `NI_M5_INDEX1=1` | Pro Schlüssel eine einzelne Abfrage auswerten. |
| `NI_M5_SPLIT=64` | Die Attention einer einzelnen Abfrage auf mehrere Teilsummen aufteilen. Kann die Rundung verändern. |

Mit `NI_BAL=0` nutzt der Server volle Blöcke und einen Restblock. Gleichmäßig aufgeteilte Blöcke mit unpassender Zeilenzahl überspringen die spezialisierten Matrix-Kernel.

### Experimentelles Profil für eine aktive Coding-Anfrage

Dieses Profil setzt große Prefill-Blöcke und adaptive lineare MTP-Vorschläge ein. Für den gekoppelten Sampler bei der Anfrage eine positive Temperatur, Top-k 0 und Top-p 1 wählen. Bei gleichem Seed kann sich die Ausgabe gegenüber dem bisherigen Sampler ändern. Die Begrenzung auf 65.536 Kandidaten betrifft nur den Vorschlag. Das Hauptmodell prüft alle 262.144 Einträge.

```sh
NI_M5_TILE=1 NI_M5_PIPELINE=1 NI_M5_RACE=1 NI_M5_CANDIDATES=65536 \
NI_M5_K16=1 NI_M5_GROUPS=1 NI_M5_SPLIT=128 NI_M5_GATHER=32 \
NI_M5_CHUNK=8192 NI_BAL=0 NI_M5_STREAM=1 NI_M5_DUO=1 \
NI_M5_EXPAND=1 NI_M5_ALIGN=1 NI_M5_CENTER=1 NI_M5_RECUR=1 \
NI_M5_FHT=1 NI_M5_BFS=1 NI_M5_MTP=2 NI_M5_CONFIDENCE=90 \
build/kapitsa serve --private --local --model "$MODEL" --context 524288
```

Für den Vergleich der zusätzlichen Optimierungen vor dem Start `NI_M5_VOCAB=1 NI_M5_HEADS=1 NI_M5_INDEX_SHORT=1 NI_M5_PLAIN24=1` zur Befehlszeile hinzufügen. Den Matrixindex `NI_M5_INDEX_TILE=1` getrennt prüfen. Zum Zurückschalten die jeweiligen Variablen aus der Umgebung entfernen. Für die Kernel-Schalter gilt die oben beschriebene Profilauswahl.

`NI_M5_CACHE_SLOTS=1` lädt die Slot-Indizes der gerouteten Experten bei der gruppierten 32er-Variante einmal pro Lane. Der Versuch ist standardmäßig deaktiviert und verändert den Pfad für weniger als acht Zeilen nicht.

Für den Versuch mit langem Kontext zusätzlich `NI_M5_INDEX_TILE=1 NI_M5_PACK_INDEX=1 NI_M5_INDEX_VERIFY=1 NI_M5_WIDE_FHT=1 NI_M5_AFFINE_BATCH=1` verwenden. Mit zusätzlichem `NI_M5_PACK_QUERY=1` werden auch die Abfragen einmal pro geeignetem Block in der Reihenfolge der SIMD-Lanes abgelegt. Dazu dient der vorhandene temporäre Puffer der Attention. Unvollständige Kacheln verwenden den bisherigen Pfad. Bei einer Gegenprüfung zwischen serieller Generierung und MTP die beiden Matrixindex-Schalter auf beiden Seiten gleich setzen. `mistral5_check` ohne `--short` prüft auch die Auswahl bis 524.288 Schlüssel einschließlich Randfällen für die letzte Kachel. Eine Prüfung mit synthetischen Schlüsseln ersetzt keinen vollständigen Durchlauf.

Für den Versuch mit gemeinsam genutzten Schlüsseln und Werten zusätzlich `NI_M5_HEADS4=1 NI_M5_SPLIT_PAIR=1` setzen. Bei mindestens 32 Zeilen verarbeitet eine Gruppe vier Attention-Köpfe. Dieser Schalter hat Vorrang vor `NI_M5_HEADS`. Die Reduktion verwendet denselben Zwischenspeicher nacheinander für alle vier Köpfe. `NI_M5_SPLIT_PAIR` wirkt nur zusammen mit `NI_M5_SPLIT` und bündelt zwei Köpfe pro Teilbereich bei der Generierung. Anzahl und Reihenfolge der Teilbereiche bleiben gleich. Die GPU-Tests vergleichen die vier Köpfe mit dem Einzelpfad und die Teilresultate der beiden Köpfe vor der Reduktion byteweise mit der bisherigen Aufteilung.

Der Block mit 8.192 Tokens benötigt mehr temporären Speicher als ein Block mit 4.096 Tokens. Bei knapper Speicherreserve zuerst die Blockgröße reduzieren und erneut messen.

Der Score-Puffer für die spärliche Attention umfasst maximal 128 Abfragen gleichzeitig und belegt damit höchstens 256 MiB. Große Blöcke erhöhen den Speicherbedarf anderer Arbeitsbereiche und können weitere Anfragen länger warten lassen. Die Tests messen jeweils eine aktive Anfrage.

Für den Vergleich denselben Modellordner und identische Anfragen verwenden. Prompt Processing mit kaltem Präfixcache und Token Generation separat erfassen. Anzahl der Ein- und Ausgabetokens, Sampling, Tool-Ergebnis und vorzeitige Abbrüche mitprüfen. Die Messung mit `--arithmetic` verwendet dieselben Registeroperanden über viele Iterationen. Sie zeigt den Durchsatz für die getestete Kachel ohne laufendes Nachladen der Gewichte. Die synthetischen Kernelzeiten aus `mistral5_check` und `mistral5_matrix` dienen zur Diagnose. Sie messen keinen vollständigen Prompt.

## Quellen

Die Trellis-Dekodierung folgt der [FITQ-Formatspezifikation](https://github.com/Morrowmake/fitq) von Morrowmake, Abschnitte 6 und 7 (CC BY 4.0). Die Implementierung passt die Bitfenster und Koeffizienten für den nativen Metal-Pfad an.

## Native Tool-Aufrufe

Bei automatischer Tool-Auswahl erzeugt Nano `[TOOL_CALLS]name[ARGS]{...}`. Der Server baut pro Anfrage aus den angebotenen Funktionsnamen einschließlich nachgereichter Definitionen einen Präfixbaum. Er akzeptiert nur verlustfrei tokenisierbare Namen ohne Steuerzeichen des Tokenizers. Ein Name darf maximal 4.096 Bytes lang sein. Der Baum ist auf 262.144 Knoten begrenzt.

Die GPU sperrt verwaiste `[ARGS]` vor der Tokenauswahl und erlaubt nach `[TOOL_CALLS]` nur noch Fortsetzungen zu einem angebotenen Namen. Ist ein vollständiger Name zugleich Präfix eines anderen, bleiben beide Möglichkeiten offen. Während des Reasonings und ohne angebotene Tools kann kein Aufruf beginnen. Die Prüfung umfasst das erste Ausgabetoken, serielle Schritte und alle Zielzeilen bei MTP. Der Entwurf darf weiterhin beliebige Tokens vorschlagen. Nur vom gefilterten Hauptmodell bestätigte Vorschläge gelangen in die Ausgabe. Die Zustände liegen getrennt je Slot und werden bei jeder Anfrage neu initialisiert.

Bei Temperatur null wählt Nano das höchste verbleibende Logit über die vorhandenen Argmax-Kernel aus. Der probabilistische Sampler setzt eine positive Temperatur voraus.

Der Parser akzeptiert vollständige Aufrufe mit JSON-Objekt und deklariertem Namen. Die Maske ersetzt weder eine vollständige Schema-Prüfung der Argumente noch eine Berechtigungsprüfung des ausführenden Clients. Normaler Text kann weiterhin einen Tool-Namen enthalten. Anfragen mit erzwungener XML-Tool-Grammatik, etwa `strict: true`, vorgeschriebene oder namentlich erzwungene Aufrufe, bleiben für Nano abgewiesen. JSON-Ausgabe ohne Tools ist davon unabhängig.

```sh
cmake --build build --target mistral5_tools_test mistral5_protocol_test
build/mistral5_protocol_test "$MODEL"
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 build/mistral5_tools_test "$MODEL"
build/mistral5_tools_test "$MODEL"
```

Der GPU-Test benötigt den Nano-Tokenizer und prüft unter anderem konkurrierende Namen, absichtlich fehlerhafte Logits, den zweiten Ast einer Verifikation und die Rücknahme verworfener Vorschläge. Die Zeitangaben am Ende messen nur den Maskenkernel. Für den Leistungsvergleich der gesamten Engine sind getrennte Läufe mit demselben Modell, Prompt, Cachezustand, Seed und Sampling nötig.
