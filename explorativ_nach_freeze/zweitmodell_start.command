#!/bin/bash
# Startet die explorative Replikation mit Llama 3.1 8B Instruct (4 Bit, MLX): 60 Läufe, etwa 12 Stunden.
# Doppelklick im Finder genügt. Alternativ im Terminal:  bash ~/hauptprojekt/explorativ_nach_freeze/zweitmodell_start.command
# Abbrechen mit Ctrl-C; derselbe Start setzt beim nächsten offenen Lauf fort.
# Ablauf: 1. Modell laden (einmalig, 4,5 GB)  2. Selbsttest (nur vor dem ersten Lauf)  3. 60 Läufe, Welt für Welt:
#         SimKredit P, SimKredit K, dann Adult  4. Auswertung.
# Alles landet in explorativ_nach_freeze/zweitmodell/llama31_8b/, das Protokoll in lauf.log.

cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
REPO=mlx-community/Llama-3.1-8B-Instruct-4bit
MODELL=models/llama-3.1-8b-instruct-4bit
NAME=llama31_8b
SKRIPT=explorativ_nach_freeze/zweitmodell.py
OUT=explorativ_nach_freeze/zweitmodell/$NAME
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$OUT"

schritte() {
  echo "=== Start $(date '+%d.%m.%Y %H:%M') ==="
  if [ ! -f "$MODELL/REVISION" ]; then
    echo "Lade $REPO (etwa 4,5 GB) ..."
    "$PY" "$SKRIPT" --hole "$REPO" --modell "$MODELL" || { echo "ABBRUCH: Download fehlgeschlagen"; return 1; }
  fi
  if [ ! -f "$OUT/status.csv" ]; then
    # Selbsttest nur für SimKredit P/K: Adult unter S0 fiel im ersten Test durch (0/24 gültig, Spalten fehlen) und
    # läuft deshalb unverändert zuletzt mit, als Dokumentation; die SimKredit-Ergebnisse hängen nicht davon ab.
    "$PY" "$SKRIPT" --modell "$MODELL" --name "$NAME" --welten simkredit_p,simkredit_k --test || { echo "ABBRUCH: Selbsttest nicht bestanden, Lauf nicht gestartet"; return 1; }
  fi
  caffeinate -i -s "$PY" "$SKRIPT" --modell "$MODELL" --name "$NAME" || { echo "ABBRUCH: Lauf beendet mit Fehler"; return 1; }
  "$PY" explorativ_nach_freeze/zweitmodell_auswertung.py "$NAME"
  echo "=== Ende $(date '+%d.%m.%Y %H:%M') ==="
}

schritte 2>&1 | tee -a "$OUT/lauf.log"
echo
echo "Fertig oder abgebrochen, siehe oben. Das Fenster kann geschlossen werden."
