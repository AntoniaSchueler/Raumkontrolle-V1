Ältere Nachrichten werden geladen…
Eingefügter Text.txtDokument
23s nachgedacht

Ich habe deine komplette app.py angesehen. Jetzt sehe ich mehrere konkrete Fehler, die die wiederholten IndentationError verursachen.

Wir müssen nicht jedes Mal einzelne Zeilen reparieren. Bitte mache diese 3 Korrekturen direkt in GitHub.
1. Fehler bei Zeile 140

Suche diese Zeile:
""", unsafe_allow_html=True)

Sie steht direkt unter dem bereits korrekt abgeschlossenen CSS-Block.

Lösche diese zusätzliche Zeile vollständig.
2. Fehler bei Zeile 158

Du hast die Funktion get_connection() doppelt.

Suche:
def get_connection():

def get_connection():
    (BASE / "data").mkdir(exist_ok=True)
    return sqlite3.connect(DB)

Ersetze alles durch:
def get_connection():
    (BASE / "data").mkdir(exist_ok=True)
    return sqlite3.connect(DB)
3. Fehler bei der Raum-Bestätigung

Suche diesen Abschnitt:
elif st.session_state.stage == "confirm":

    st.title("Raumkontrolle")

    room = st.session_state.active_room


st.info(f"{room} bestätigen")


    confirmed = st.checkbox(
        "Ich bestätige die Raumkontrolle."
    )

Ersetze ihn durch:
elif st.session_state.stage == "confirm":

    st.title("Raumkontrolle")

    room = st.session_state.active_room

    st.info(f"{room} bestätigen")

    confirmed = st.checkbox(
        "Ich bestätige die Raumkontrolle."
    )

Wichtig: st.info muss genauso weit eingerückt sein wie st.title und room.
Danach

    Klicke in GitHub auf Commit changes.

    Warte, bis Streamlit die App neu gestartet hat.

    Öffne deine Streamlit-App erneut.

Mein Vorschlag: Wir sollten danach die gesamte app.py einmal auf Syntaxfehler überprüfen, damit nicht wieder bei jeder neuen Zeile ein anderer Fehler auftaucht.
kannst du mir einfach den gesamten code nochmal ohne fehler schicken?
1m 10s nachgedacht

Ja! Ich habe deine komplette app.py neu zusammengesetzt und die Fehler korrigiert. ❤️
Syntaxprüfung erfolgreich

Hier ist deine vollständige, korrigierte Datei:

raumkontrolle_app.py

Vollständiger Python-Code · ca. 15 KB
Geprüft

Vollständigen Code herunterladen
So setzt du ihn in GitHub ein:

    Lade die Datei oben herunter.

    Öffne dein GitHub-Repository Raumkontrolle-V1.

    Öffne app.py.

    Klicke auf den Stift (Bearbeiten).

    Markiere den gesamten bisherigen Code mit Strg + A.

    Füge den vollständigen Inhalt der heruntergeladenen Datei ein.

    Klicke auf Commit changes.

Danach startet Streamlit die App neu.

Wichtig: Die Syntax ist geprüft. Die KI-Modelle müssen weiterhin unter den im Code angegebenen Dateinamen und Ordnern in GitHub liegen.
raumkontrolle_app.pyCode


from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sqlite3
import hashlib

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf


# =====================================================
# 1. GRUNDEINSTELLUNGEN
# =====================================================

BASE = Path(__file__).resolve().parent
TZ = ZoneInfo("Europe/Berlin")
DB = BASE / "data" / "raumkontrolle.db"

ROOMS = ["Raum 174", "Raum 204"]

# Dateinamen und Ordner muessen genau mit GitHub uebereinstimmen.
ROOM_MODEL = BASE / "models" / "room" / "r keras_model.h5"
ROOM_LABELS = BASE / "models" / "room" / "r labels.txt"

CHAIR_MODEL = BASE / "models" / "chairs" / "c keras_model.h5"
CHAIR_LABELS = BASE / "models" / "chairs" / "c labels.txt"

LOGO = BASE / "logo.png"

st.set_page_config(
    page_title="Raumkontrolle",
    page_icon="🏫",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# =====================================================
# 2. DESIGN
# =====================================================

st.markdown(
    """
    <style>
    :root {
        --red: #920D30;
        --dark-red: #700A24;
        --light-red: #F8E9ED;
        --anthracite: #343434;
    }

    .stApp {
        background-color: #F8F5F6;
        color: var(--anthracite);
    }

    section.main {
        background-color: #F8F5F6;
    }

    section.main > div {
        padding-top: 2rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #920D30;
        border-right: none;
    }

    section[data-testid="stSidebar"] * {
        color: white !important;
    }

    h1, h2, h3 {
        color: #920D30 !important;
        font-weight: 650;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: white;
        border-radius: 12px;
    }

    .stButton > button {
        background-color: #920D30;
        color: white;
        border: 1px solid #920D30;
        border-radius: 9px;
        font-weight: 600;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background-color: #700A24;


