from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import sqlite3

import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

class CompatibleDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
    def __init__(self, *args, **kwargs):
        kwargs.pop("groups", None)
        super().__init__(*args, **kwargs)



# ============================================================
# 1. KONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
TIMEZONE = ZoneInfo("Europe/Berlin")
DATA_DIR = BASE_DIR / "data"
DATABASE = DATA_DIR / "raumkontrolle.db"

ROOMS = ("Raum 174", "Raum 204")

# Diese Pfade muessen exakt den Dateinamen in GitHub entsprechen.
ROOM_MODEL_PATH = BASE_DIR / "r keras_model.h5"
ROOM_LABELS_PATH = BASE_DIR / "r labels.txt"

CHAIR_MODEL_PATH = BASE_DIR / "c keras_model.h5"
CHAIR_LABELS_PATH = BASE_DIR / "c labels.txt"

LOGO_PATH = BASE_DIR / "logo.png"

ROOM_CONFIDENCE_MIN = 0.70
CHAIR_CONFIDENCE_MIN = 0.85
CHAIR_AGREEMENT_MIN = 0.75
MIN_PHOTOS = 2
IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="Raumkontrolle",
    page_icon="🏫",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ============================================================
# 2. DESIGN
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --brand: #920D30;
        --brand-dark: #700A24;
        --brand-soft: #F8E9ED;
        --page: #F8F5F6;
        --ink: #343434;
        --muted: #71676A;
        --line: #E8D8DD;
    }

    .stApp {
        background: var(--page);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(248, 245, 246, 0.92);
    }

    .block-container {
        max-width: 820px;
        padding-top: 1.7rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: var(--brand) !important;
        letter-spacing: -0.02em;
    }

    h1 {
        font-weight: 750 !important;
    }

    p, label, .stMarkdown {
        color: var(--ink);
    }

    .hero {
        background: linear-gradient(135deg, #920D30 0%, #700A24 100%);
        color: white;
        padding: 1.35rem 1.5rem;
        border-radius: 18px;
        margin: 0.4rem 0 1.25rem 0;
        box-shadow: 0 8px 24px rgba(112, 10, 36, 0.14);
    }

    .hero h1 {
        color: white !important;
        margin: 0 0 0.35rem 0;
        font-size: 1.9rem;
    }

    .hero p {
        color: rgba(255,255,255,0.9);
        margin: 0;
        font-size: 0.98rem;
    }

    .soft-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 1rem 1.15rem;
        margin: 0.65rem 0;
    }

    .soft-note {
        background: var(--brand-soft);
        border-left: 4px solid var(--brand);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin: 0.7rem 0 1rem 0;
    }

    .muted {
        color: var(--muted);
        font-size: 0.9rem;
    }

    .stButton > button {
        background: var(--brand);
        color: white;
        border: 1px solid var(--brand);
        border-radius: 10px;
        min-height: 2.8rem;
        font-weight: 650;
    }

    .stButton > button:hover {
        background: var(--brand-dark);
        color: white;
        border-color: var(--brand-dark);
    }

    .stButton > button:focus {
        box-shadow: 0 0 0 0.2rem rgba(146, 13, 48, 0.18);
    }

    [data-testid="stFileUploader"],
    [data-testid="stCameraInput"] {
        background: white;
        border: 1px dashed #C98A9C;
        border-radius: 13px;
        padding: 0.65rem;
    }

    [data-testid="stExpander"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    hr {
        border-color: var(--line);
    }

    @media (max-width: 640px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1rem;
        }
        .hero {
            padding: 1.1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. DATENBANK
# ============================================================

def get_connection():
    """Oeffnet eine SQLite-Verbindung und legt den Datenordner bei Bedarf an."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE, timeout=30)


def init_database():
    """Legt die Tabelle fuer die taeglichen Raumkontrollen an."""
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room TEXT NOT NULL,
                check_date TEXT NOT NULL,
                checked_at TEXT NOT NULL,
                chair_status TEXT NOT NULL,
                photo_count INTEGER NOT NULL,
                UNIQUE(room, check_date)
            )
            """
        )
        connection.commit()


def current_date():
    return datetime.now(TIMEZONE).date().isoformat()


def current_timestamp():
    return datetime.now(TIMEZONE).isoformat(timespec="seconds")


def save_check(room, chair_status, photo_count):
    """Speichert eine Kontrolle; pro Raum und Tag bleibt ein Eintrag bestehen."""
    if room not in ROOMS:
        raise ValueError("Unbekannter Raum.")

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO checks
                (room, check_date, checked_at, chair_status, photo_count)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(room, check_date) DO UPDATE SET
                checked_at = excluded.checked_at,
                chair_status = excluded.chair_status,
                photo_count = excluded.photo_count
            """,
            (room, current_date(), current_timestamp(), chair_status, int(photo_count)),
        )
        connection.commit()


def get_checked_rooms():
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT room FROM checks WHERE check_date = ?",
            (current_date(),),
        ).fetchall()
    return {row[0] for row in rows}


# ============================================================
# 4. LOGO UND MODELLDATEIEN
# ============================================================

def show_header():
    if LOGO_PATH.is_file():
        left, center, right = st.columns([1, 3, 1])
        with center:
            st.image(str(LOGO_PATH), use_container_width=True)

    st.markdown(
        """
        <div class="hero">
            <h1>Raumkontrolle</h1>
            <p>Gemeinsam für ordentliche und vorbereitete Klassenräume.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def required_model_files():
    return (
        ROOM_MODEL_PATH,
        ROOM_LABELS_PATH,
        CHAIR_MODEL_PATH,
        CHAIR_LABELS_PATH,
    )


def missing_model_files():
    return [path for path in required_model_files() if not path.is_file()]


def parse_labels(labels_path):
    """Liest Labels aus Dateien im Format '0 Label' oder 'Label'."""
    labels = []

    with labels_path.open("r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1].strip())
            else:
                labels.append(line)

    if not labels:
        raise ValueError(f"Die Labeldatei ist leer: {labels_path.name}")

    return labels


@st.cache_resource(show_spinner="KI-Modelle werden geladen ...")
def load_model(model_path_string, labels_path_string):
    model_path = Path(model_path_string)
    labels_path = Path(labels_path_string)

    model = tf.keras.models.load_model(
        str(model_path),
        compile=False,
        custom_objects={
            "DepthwiseConv2D": CompatibleDepthwiseConv2D
        }
    )

    labels = parse_labels(labels_path)

    output_shape = model.output_shape
    if isinstance(output_shape, list):
        raise ValueError(
            "Das Modell besitzt mehrere Ausgaben; erwartet wird eine Klassifikation."
        )

    return model, labels

def normalise_room(label):
    text = str(label).strip().lower()

    if "174" in text:
        return "Raum 174"
    if "204" in text:
        return "Raum 204"

    return None


# ============================================================
# 5. BILDAUSWERTUNG
# ============================================================

def predict(model, labels, image):
    """Wertet ein Bild mit dem Teachable-Machine-Modell aus."""
    image = image.convert("RGB").resize(IMAGE_SIZE)

    array = np.asarray(image, dtype=np.float32)
    array = (array / 127.5) - 1.0
    array = np.expand_dims(array, axis=0)

    raw_result = model.predict(array, verbose=0)
    result = np.asarray(raw_result).reshape(-1)

    if result.size != len(labels):
        raise ValueError(
            "Die Anzahl der Modell-Ausgaben passt nicht zur Anzahl der Labels."
        )

    if not np.all(np.isfinite(result)):
        raise ValueError("Das Modell hat ungueltige Werte geliefert.")

    probabilities = {
        label: float(result[index])
        for index, label in enumerate(labels)
    }

    best_index = int(np.argmax(result))

    return {
        "label": labels[best_index],
        "confidence": float(result[best_index]),
        "probabilities": probabilities,
    }


def evaluate_photos(photos, chair_labels):
    """Mittelt die Stuhl-Wahrscheinlichkeiten ueber alle aufgenommenen Fotos."""
    if not photos:
        return None

    average_probabilities = {
        label: float(
            np.mean(
                [
                    photo["chair_probabilities"].get(label, 0.0)
                    for photo in photos
                ]
            )
        )
        for label in chair_labels
    }

    best_label = max(average_probabilities, key=average_probabilities.get)
    confidence = average_probabilities[best_label]

    agreement = sum(
        photo["chair_label"] == best_label for photo in photos
    ) / len(photos)

    label_text = best_label.casefold()
    chairs_are_up = ("oben" in label_text) or ("hoch" in label_text)

    return {
        "label": best_label,
        "confidence": confidence,
        "agreement": agreement,
        "chairs_are_up": chairs_are_up,
    }


# ============================================================
# 6. SESSION-STATUS
# ============================================================

def initialise_session_state():
    defaults = {
        "stage": "capture",
        "photos": [],
        "active_room": None,
        "camera_key": 0,
        "seen_hashes": set(),
        "notice": "",
        "chair_result": None,
    }

    for key, default_value in defaults.items():
        if key not in st.session_state:
            # Mutable Standardwerte nicht zwischen Sessions teilen.
            st.session_state[key] = (
                set(default_value) if isinstance(default_value, set)
                else list(default_value) if isinstance(default_value, list)
                else default_value
            )


def reset_app():
    st.session_state.stage = "capture"
    st.session_state.photos = []
    st.session_state.active_room = None
    st.session_state.camera_key += 1
    st.session_state.seen_hashes = set()
    st.session_state.notice = ""
    st.session_state.chair_result = None


# ============================================================
# 7. SEITENBEREICHE
# ============================================================

def show_model_setup_error(missing_files):
    st.error("Die KI-Modelldateien wurden nicht vollstaendig gefunden.")
    st.markdown("Bitte kontrolliere die folgenden Pfade im GitHub-Repository:")
    for path in missing_files:
        st.code(str(path.relative_to(BASE_DIR)))

    st.info(
        "Die Ordner- und Dateinamen muessen exakt uebereinstimmen. "
        "Die Datei `logo.png` ist optional; die vier KI-Dateien sind erforderlich."
    )


def load_application_models():
    missing = missing_model_files()
    if missing:
        show_model_setup_error(missing)
        return None

    try:
        room_model, room_labels = load_model(
            str(ROOM_MODEL_PATH), str(ROOM_LABELS_PATH)
        )
        chair_model, chair_labels = load_model(
            str(CHAIR_MODEL_PATH), str(CHAIR_LABELS_PATH)
        )
        return room_model, room_labels, chair_model, chair_labels

    except Exception as error:
        st.error(
            "Die KI-Modelle konnten nicht geladen werden. "
            "Bitte pruefe Modell- und Labeldateien sowie die installierten Pakete."
        )
        with st.expander("Technische Fehlermeldung"):
            st.code(str(error))
        return None


def show_capture_page(models):
    st.markdown("### 1. Raum fotografieren")
    st.markdown(
        '<div class="soft-note">Bitte fotografiere den Raum gemaess der '
        'Abbildung bzw. den Vorgaben vor Ort. Fuer eine verlaesslichere '
        'Einschaetzung werden mindestens zwei unterschiedliche Perspektiven benoetigt.</div>',
        unsafe_allow_html=True,
    )

    room_model, room_labels, chair_model, chair_labels = models

    if st.session_state.notice:
        st.warning(st.session_state.notice)

    photo = st.camera_input(
        "Foto aufnehmen",
        key=f"camera_{st.session_state.camera_key}",
    )

    if photo is not None:
        image_bytes = photo.getvalue()
        digest = hashlib.sha256(image_bytes).hexdigest()

        if digest not in st.session_state.seen_hashes:
            try:
                image = Image.open(photo).convert("RGB")

                room_result = predict(room_model, room_labels, image)
                chair_result = predict(chair_model, chair_labels, image)

                detected_room = normalise_room(room_result["label"])

                if detected_room is None:
                    st.session_state.notice = (
                        "Der Raum konnte nicht als Raum 174 oder Raum 204 "
                        "erkannt werden. Bitte fotografiere erneut."
                    )

                elif room_result["confidence"] < ROOM_CONFIDENCE_MIN:
                    st.session_state.notice = (
                        "Die Raumerkennung ist noch unsicher. "
                        "Bitte nimm ein neues, gut ausgeleuchtetes Foto auf."
                    )

                elif (
                    st.session_state.active_room is not None
                    and detected_room != st.session_state.active_room
                ):
                    st.session_state.notice = (
                        "Auf dem Foto wurde ein anderer Raum erkannt. "
                        "Bitte starte die Kontrolle neu."
                    )

                else:
                    st.session_state.active_room = detected_room
                    st.session_state.photos.append(
                        {
                            "room": detected_room,
                            "room_confidence": room_result["confidence"],
                            "chair_label": chair_result["label"],
                            "chair_confidence": chair_result["confidence"],
                            "chair_probabilities": chair_result["probabilities"],
                        }
                    )
                    st.session_state.seen_hashes.add(digest)
                    st.session_state.notice = ""

                st.session_state.camera_key += 1
                st.rerun()

            except Exception as error:
                st.session_state.camera_key += 1
                st.session_state.notice = (
                    "Das Foto konnte nicht ausgewertet werden. "
                    "Bitte versuche es erneut."
                )
                with st.expander("Technische Fehlermeldung"):
                    st.code(str(error))
                st.rerun()

    photos = st.session_state.photos

    if not photos:
        st.caption("Bisher wurde noch kein Foto erfolgreich ausgewertet.")
        return

    st.markdown("---")
    st.markdown("### 2. Aufnahme-Ergebnis")

    col_room, col_photos = st.columns(2)
    with col_room:
        st.metric("Erkannter Raum", st.session_state.active_room)
    with col_photos:
        st.metric("Ausgewertete Fotos", len(photos))

    for index, result in enumerate(photos, start=1):
        st.caption(
            f"Foto {index}: {result['chair_label']} "
            f"({result['chair_confidence']:.0%} Modell-Sicherheit)"
        )

    evaluation = evaluate_photos(photos, chair_labels)

    if len(photos) < MIN_PHOTOS:
        remaining = MIN_PHOTOS - len(photos)
        st.info(
            f"Bitte nimm noch {remaining} weiteres Foto aus einer "
            "anderen Perspektive auf."
        )

    elif evaluation is None:
        st.warning("Die Fotos konnten nicht zusammengefasst werden.")

    elif (
        evaluation["confidence"] < CHAIR_CONFIDENCE_MIN
        or evaluation["agreement"] < CHAIR_AGREEMENT_MIN
    ):
        st.warning(
            "Die Stuhl-Erkennung ist noch nicht eindeutig genug. "
            "Bitte nimm ein weiteres Foto aus einer anderen Perspektive auf."
        )
        st.caption(
            f"Durchschnittliche Sicherheit: {evaluation['confidence']:.0%} · "
            f"Uebereinstimmung: {evaluation['agreement']:.0%}"
        )

    elif not evaluation["chairs_are_up"]:
        st.error(
            "Die Stuehle wurden noch nicht als hochgestellt erkannt. "
            "Bitte korrigiere den Raum und starte die Aufnahme erneut."
        )

    else:
        st.success("Die Stuehle wurden als hochgestellt erkannt.")
        st.caption(
            f"Durchschnittliche Sicherheit: {evaluation['confidence']:.0%} · "
            f"Uebereinstimmung: {evaluation['agreement']:.0%}"
        )
        st.session_state.chair_result = evaluation["label"]
        st.session_state.stage = "confirm"
        st.rerun()

    if st.button("Aufnahme neu beginnen", use_container_width=True):
        reset_app()
        st.rerun()


def show_confirmation_page():
    st.markdown("### 3. Kontrolle bestaetigen")
    room = st.session_state.active_room

    st.markdown(
        f'<div class="soft-card"><strong>{room}</strong><br>'
        '<span class="muted">Die KI hat die Stuehle als hochgestellt erkannt. '
        'Bitte bestaetige die Kontrolle.</span></div>',
        unsafe_allow_html=True,
    )

    confirmed = st.checkbox("Ich bestaetige die Raumkontrolle.")

    if st.button(
        "Kontrolle verbindlich speichern",
        disabled=not confirmed,
        use_container_width=True,
    ):
        try:
            save_check(
                room,
                st.session_state.chair_result or "Hochgestellt",
                len(st.session_state.photos),
            )
            st.session_state.stage = "success"
            st.rerun()
        except Exception as error:
            st.error("Die Kontrolle konnte nicht gespeichert werden.")
            with st.expander("Technische Fehlermeldung"):
                st.code(str(error))

    if st.button("Zurueck zur Aufnahme", use_container_width=True):
        st.session_state.stage = "capture"
        st.rerun()


def show_success_page():
    st.markdown(
        """
        <div class="soft-card">
            <h2>Kontrolle erfolgreich gespeichert</h2>
            <p>Der Raum wurde als ordentlich erkannt. Vielen Dank fuer die
            Unterstuetzung und dafuer, unsere Raeume sauber und vorbereitet
            zu halten!</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Weitere Raumkontrolle", use_container_width=True):
        reset_app()
        st.rerun()


def show_daily_overview():
    with st.expander("Tagesuebersicht", expanded=False):
        try:
            checked_rooms = get_checked_rooms()

            for room in ROOMS:
                if room in checked_rooms:
                    st.success(f"{room}: Heute kontrolliert")
                else:
                    st.warning(f"{room}: Heute noch nicht kontrolliert")

            st.caption(
                "Die Uebersicht zeigt nur den Kontrollstatus und keine Namen "
                "von Schuelerinnen, Schuelern oder Lehrkraeften."
            )
        except Exception as error:
            st.error("Die Tagesuebersicht konnte nicht geladen werden.")
            with st.expander("Technische Fehlermeldung"):
                st.code(str(error))


# ============================================================
# 8. HAUPTPROGRAMM
# ============================================================

def main():
    initialise_session_state()

    try:
        init_database()
    except Exception as error:
        st.error("Die Datenbank konnte nicht initialisiert werden.")
        with st.expander("Technische Fehlermeldung"):
            st.code(str(error))
        st.stop()

    show_header()

    if st.session_state.stage == "capture":
        models = load_application_models()
        if models is not None:
            show_capture_page(models)

    elif st.session_state.stage == "confirm":
        show_confirmation_page()

    elif st.session_state.stage == "success":
        show_success_page()

    else:
        st.session_state.stage = "capture"
        st.rerun()

    st.markdown("---")
    show_daily_overview()
    st.caption("Raumkontrolle · Speicherung der Tageskontrolle ohne Namen")


if __name__ == "__main__":
    main()
