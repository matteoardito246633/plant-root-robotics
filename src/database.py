"""
Database Module for RootLens.

Manages a SQLite database for storing uploaded images,
prediction results, and per-lane root features.

The database file is created at ``src/rootlens.db`` on first import.
"""

import json
import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "rootlens.db"


def get_connection():
    """Open a connection to the SQLite database.

    :returns: SQLite connection with row factory set to
        ``sqlite3.Row`` for dict-like access.
    :rtype: sqlite3.Connection
    """
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create database tables if they don't exist.

    Creates the ``images``, ``predictions``, ``root_features``, ``models``,
    and ``request_events`` tables. Safe to call multiple times.
    """
    logger.info("Initialising database at: %s", DB_PATH)
    conn = get_connection()

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS images (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            filename        TEXT NOT NULL,
            image_path      TEXT NOT NULL,
            width           INTEGER,
            height          INTEGER,
            uploaded_at     TEXT NOT NULL DEFAULT (datetime('now')),
            training_status TEXT NOT NULL DEFAULT 'undecided',
            training_stem   TEXT,
            feedback        TEXT
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id        INTEGER NOT NULL,
            confidence      REAL,
            inference_time  REAL,
            model_version   TEXT DEFAULT 'v1',
            predicted_at    TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (image_id) REFERENCES images(id)
        );

        CREATE TABLE IF NOT EXISTS root_features (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id   INTEGER NOT NULL,
            lane            INTEGER NOT NULL,
            length_px       REAL,
            tip_x           INTEGER,
            tip_y           INTEGER,
            confidence      REAL,
            path_json       TEXT,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id)
        );

        CREATE TABLE IF NOT EXISTS models (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            name            TEXT NOT NULL UNIQUE,
            model_path      TEXT NOT NULL,
            version         INTEGER,
            best_f1         REAL,
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            is_active       INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS request_events (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            occurred_at TEXT NOT NULL DEFAULT (datetime('now')),
            endpoint    TEXT NOT NULL,
            image_id    INTEGER,
            status      TEXT NOT NULL,
            error_type  TEXT,
            latency_ms  REAL
        );
    """
    )

    conn.commit()
    conn.close()
    logger.info("Database initialised successfully")


def insert_image(filename, image_path, width, height):
    """Insert an uploaded image and return its ID.

    :param filename: Original filename of the uploaded image.
    :type filename: str
    :param image_path: Full path where the image is stored on disk.
    :type image_path: str
    :param width: Image width in pixels.
    :type width: int
    :param height: Image height in pixels.
    :type height: int
    :returns: Auto-generated database ID of the inserted image.
    :rtype: int
    """
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO images (filename, image_path, width, height) "
        "VALUES (?, ?, ?, ?)",
        (filename, image_path, width, height),
    )
    image_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logger.info("Inserted image '%s' with id=%d", filename, image_id)
    return image_id


def set_training_status(image_id, status, training_stem=None):
    """Set an image's training decision and (optionally) its stored stem.

    :param image_id: Database ID of the image.
    :type image_id: int
    :param status: One of ``'undecided'``, ``'accepted'``, ``'rejected'``.
    :type status: str
    :param training_stem: Stem under which the accepted pair was stored in
        the training folders. Pass ``None`` to leave it unchanged.
    :type training_stem: str or None
    """
    conn = get_connection()
    if training_stem is None:
        conn.execute(
            "UPDATE images SET training_status = ? WHERE id = ?",
            (status, image_id),
        )
    else:
        conn.execute(
            "UPDATE images SET training_status = ?, training_stem = ? " "WHERE id = ?",
            (status, training_stem, image_id),
        )
    conn.commit()
    conn.close()
    logger.info("Image id=%d training_status set to '%s'", image_id, status)


def set_feedback(image_id, feedback):
    """Store (or overwrite) the reviewer's feedback note for an image.

    One note per image, covering the image and its predicted mask. Used for
    rejected images; calling it again overwrites the previous note.

    :param image_id: Database ID of the image.
    :type image_id: int
    :param feedback: Free-text feedback. An empty string clears the note
        (stored as ``NULL``).
    :type feedback: str
    """
    conn = get_connection()
    conn.execute(
        "UPDATE images SET feedback = ? WHERE id = ?",
        (feedback if feedback else None, image_id),
    )
    conn.commit()
    conn.close()
    logger.info(
        "Image id=%d feedback updated (%d chars)", image_id, len(feedback or "")
    )


def insert_prediction(image_id, confidence, inference_time, model_version="v1"):
    """Insert a prediction result and return its ID.

    :param image_id: ID of the image this prediction belongs to.
    :type image_id: int
    :param confidence: Overall confidence score (0.0 to 1.0).
    :type confidence: float
    :param inference_time: Time taken for inference in seconds.
    :type inference_time: float
    :param model_version: Model version identifier. Defaults to ``'v1'``.
    :type model_version: str
    :returns: Auto-generated database ID of the inserted prediction.
    :rtype: int
    """
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO predictions "
        "(image_id, confidence, inference_time, model_version) "
        "VALUES (?, ?, ?, ?)",
        (image_id, confidence, inference_time, model_version),
    )
    prediction_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logger.info(
        "Inserted prediction id=%d for image_id=%d " "(confidence=%.4f, time=%.2fs)",
        prediction_id,
        image_id,
        confidence,
        inference_time,
    )
    return prediction_id


def insert_root_features(prediction_id, lengths, paths, confidences):
    """Insert per-lane root features for a prediction.

    Stores one row per lane with length, tip coordinates,
    confidence, and the full path as a JSON array.

    :param prediction_id: ID of the prediction these features belong to.
    :type prediction_id: int
    :param lengths: Root length in pixels for each lane.
    :type lengths: list[int]
    :param paths: List of ``(y, x)`` coordinate paths for each lane.
    :type paths: list[list[tuple]]
    :param confidences: Confidence score for each lane.
    :type confidences: list[float]
    """
    conn = get_connection()

    for lane in range(len(lengths)):
        tip = paths[lane][-1] if paths[lane] else (0, 0)
        path_json = (
            json.dumps([[int(y), int(x)] for y, x in paths[lane]])
            if paths[lane]
            else "[]"
        )

        conn.execute(
            "INSERT INTO root_features "
            "(prediction_id, lane, length_px, tip_x, tip_y, "
            "confidence, path_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                prediction_id,
                lane + 1,
                int(lengths[lane]),
                int(tip[1]),
                int(tip[0]),
                float(confidences[lane]),
                path_json,
            ),
        )

    conn.commit()
    conn.close()
    logger.info(
        "Inserted %d lane features for prediction_id=%d",
        len(lengths),
        prediction_id,
    )


def get_all_images():
    """Get all uploaded images for the Gallery page.

    :returns: List of image records as dictionaries, ordered by
        upload date (newest first).
    :rtype: list[dict]
    """
    conn = get_connection()
    rows = conn.execute("SELECT * FROM images ORDER BY uploaded_at DESC").fetchall()
    conn.close()
    logger.debug("Retrieved %d images", len(rows))
    return [dict(r) for r in rows]


def get_image(image_id):
    """Get a single image record by ID.

    :param image_id: Database ID of the image.
    :type image_id: int
    :returns: Image record as a dictionary, or ``None`` if not found.
    :rtype: dict or None
    """
    conn = get_connection()
    row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_predictions():
    """Get all predictions joined with image info.

    :returns: List of prediction records with image metadata,
        ordered by prediction date (newest first).
    :rtype: list[dict]
    """
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT
            p.id AS prediction_id,
            i.filename,
            i.image_path,
            p.confidence,
            p.inference_time,
            p.model_version,
            p.predicted_at
        FROM predictions p
        JOIN images i ON p.image_id = i.id
        ORDER BY p.predicted_at DESC
    """
    ).fetchall()
    conn.close()
    logger.debug("Retrieved %d predictions", len(rows))
    return [dict(r) for r in rows]


def get_prediction_for_image(image_id):
    """Get the latest prediction for a specific image.

    :param image_id: Database ID of the image.
    :type image_id: int
    :returns: Prediction record as a dictionary, or ``None``
        if no prediction exists for this image.
    :rtype: dict or None
    """
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM predictions WHERE image_id = ?"
        " ORDER BY predicted_at DESC LIMIT 1",
        (image_id,),
    ).fetchone()
    conn.close()
    if row:
        logger.debug("Found prediction for image_id=%d", image_id)
    else:
        logger.debug("No prediction found for image_id=%d", image_id)
    return dict(row) if row else None


def get_prediction(prediction_id):
    """Get a single prediction joined with its image info.

    Returns the same shape as a row from :func:`get_all_predictions` plus the
    owning ``image_id``, so callers can resolve both the prediction and its
    image without a second query or a full-table scan.

    :param prediction_id: Database ID of the prediction.
    :type prediction_id: int
    :returns: Prediction record as a dictionary, or ``None`` if not found.
    :rtype: dict or None
    """
    conn = get_connection()
    row = conn.execute(
        """
        SELECT
            p.id AS prediction_id,
            p.image_id AS image_id,
            i.filename,
            i.image_path,
            p.confidence,
            p.inference_time,
            p.model_version,
            p.predicted_at
        FROM predictions p
        JOIN images i ON p.image_id = i.id
        WHERE p.id = ?
        """,
        (prediction_id,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_root_features(prediction_id):
    """Get per-lane root features for a prediction.

    :param prediction_id: Database ID of the prediction.
    :type prediction_id: int
    :returns: List of root feature records ordered by lane number.
    :rtype: list[dict]
    """
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM root_features " "WHERE prediction_id = ? ORDER BY lane",
        (prediction_id,),
    ).fetchall()
    conn.close()
    logger.debug(
        "Retrieved %d root features for prediction_id=%d",
        len(rows),
        prediction_id,
    )
    return [dict(r) for r in rows]


def get_all_root_lengths():
    """Get all nonzero root lengths for distribution charts.

    :returns: List of root lengths in pixels (excluding zeros).
    :rtype: list[float]
    """
    conn = get_connection()
    rows = conn.execute(
        "SELECT length_px FROM root_features WHERE length_px > 0"
    ).fetchall()
    conn.close()
    logger.debug("Retrieved %d root lengths", len(rows))
    return [r["length_px"] for r in rows]


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
def register_model(name, model_path, version=None, best_f1=None):
    """Insert a trained model into the registry.

    Newly registered models are **inactive** — selecting which model is
    used for inference is a manual step (see :func:`set_active_model`).

    :param name: Unique model name (e.g. ``'unet_256px_v3'``).
    :type name: str
    :param model_path: Full path to the ``.h5`` file on disk.
    :type model_path: str
    :param version: Integer version number, or ``None`` for a model that
        does not follow the ``_vN`` convention (e.g. the seeded default).
    :type version: int or None
    :param best_f1: Best validation F1 for this model, or ``None`` when
        unknown (stored as SQL ``NULL`` and shown as N/A in the UI).
    :type best_f1: float or None
    :returns: Auto-generated database ID of the inserted model.
    :rtype: int
    """
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO models (name, model_path, version, best_f1) "
        "VALUES (?, ?, ?, ?)",
        (name, model_path, version, best_f1),
    )
    model_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logger.info(
        "Registered model '%s' (id=%d, version=%s, best_f1=%s)",
        name,
        model_id,
        version,
        best_f1,
    )
    return model_id


def get_all_models():
    """Get all registered models, newest first.

    :returns: List of model records as dictionaries.
    :rtype: list[dict]
    """
    conn = get_connection()
    rows = conn.execute("SELECT * FROM models ORDER BY id DESC").fetchall()
    conn.close()
    logger.debug("Retrieved %d models", len(rows))
    return [dict(r) for r in rows]


def get_model(model_id):
    """Get a single model record by ID.

    :param model_id: Database ID of the model.
    :type model_id: int
    :returns: Model record as a dictionary, or ``None`` if not found.
    :rtype: dict or None
    """
    conn = get_connection()
    row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_active_model():
    """Get the currently selected (active) model.

    :returns: The active model record, or ``None`` if none is active.
    :rtype: dict or None
    """
    conn = get_connection()
    row = conn.execute("SELECT * FROM models WHERE is_active = 1 LIMIT 1").fetchone()
    conn.close()
    return dict(row) if row else None


def set_active_model(model_id):
    """Make ``model_id`` the active model, deactivating all others.

    :param model_id: Database ID of the model to activate.
    :type model_id: int
    :returns: ``True`` if a matching model was activated, else ``False``.
    :rtype: bool
    """
    conn = get_connection()
    exists = conn.execute("SELECT 1 FROM models WHERE id = ?", (model_id,)).fetchone()
    if not exists:
        conn.close()
        logger.warning("set_active_model: no model with id=%d", model_id)
        return False
    conn.execute("UPDATE models SET is_active = 0")
    conn.execute("UPDATE models SET is_active = 1 WHERE id = ?", (model_id,))
    conn.commit()
    conn.close()
    logger.info("Active model set to id=%d", model_id)
    return True


def next_model_version():
    """Return the next version number for a newly trained model.

    Computed as ``max(version) + 1`` over the registry, treating the
    seeded default (``version IS NULL``) as 0, so the first trained model
    is version 1.

    :rtype: int
    """
    conn = get_connection()
    row = conn.execute("SELECT MAX(version) AS v FROM models").fetchone()
    conn.close()
    current = row["v"] if row and row["v"] is not None else 0
    return current + 1


def seed_default_model_if_empty(name, model_path):
    """Seed the default model as the active model on first run.

    Only inserts when the registry is empty, so it is safe to call on every
    startup. The default carries ``version=NULL`` and ``best_f1=NULL`` and is
    marked active so the app always has a model to load.

    :param name: Display name for the default model.
    :type name: str
    :param model_path: Full path to the default ``.h5`` file.
    :type model_path: str
    :returns: The default model's ID if seeded, else ``None``.
    :rtype: int or None
    """
    conn = get_connection()
    count = conn.execute("SELECT COUNT(*) AS c FROM models").fetchone()["c"]
    if count > 0:
        conn.close()
        return None
    cursor = conn.execute(
        "INSERT INTO models (name, model_path, version, best_f1, is_active) "
        "VALUES (?, ?, NULL, NULL, 1)",
        (name, model_path),
    )
    model_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logger.info(
        "Seeded default model '%s' (id=%d) and marked it active",
        name,
        model_id,
    )
    return model_id


# ---------------------------------------------------------------------------
# Operational monitoring — request events & time-aware features
# ---------------------------------------------------------------------------
def log_request_event(
    endpoint, status, error_type=None, image_id=None, latency_ms=None
):
    """Record one request attempt (success or error) for operational metrics.

    Written on every exit path of an instrumented endpoint so that an error
    *rate* can be derived (the ``predictions`` table only records successes).

    :param endpoint: Short endpoint label, e.g. ``"predict"``.
    :type endpoint: str
    :param status: ``"success"`` or ``"error"``.
    :type status: str
    :param error_type: Taxonomy tag when ``status`` is ``"error"``, else None.
    :type error_type: str or None
    :param image_id: Image involved, if known at the point of logging.
    :type image_id: int or None
    :param latency_ms: Wall-clock handler latency in milliseconds.
    :type latency_ms: float or None
    :returns: The new event row id.
    :rtype: int
    """
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO request_events "
        "(endpoint, image_id, status, error_type, latency_ms) "
        "VALUES (?, ?, ?, ?, ?)",
        (endpoint, image_id, status, error_type, latency_ms),
    )
    event_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return event_id


def get_all_request_events():
    """Get all request events, oldest first.

    :returns: List of event records (``occurred_at``, ``endpoint``,
        ``image_id``, ``status``, ``error_type``, ``latency_ms``).
    :rtype: list[dict]
    """
    conn = get_connection()
    rows = conn.execute(
        "SELECT occurred_at, endpoint, image_id, status, error_type, "
        "latency_ms FROM request_events ORDER BY occurred_at ASC, id ASC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_features_over_time():
    """Get per-lane root features tagged with their prediction time.

    Unlike :func:`get_all_root_lengths` (which drops zeros and timestamps),
    this returns every lane — germinated or not — with ``predicted_at`` so the
    drift analysis can window observations by prediction. Zero-length lanes are
    retained because germination drift needs them; the analytics layer filters
    them out where only positive lengths are relevant.

    :returns: Rows of ``{prediction_id, predicted_at, length_px, confidence}``
        ordered chronologically.
    :rtype: list[dict]
    """
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT
            rf.prediction_id AS prediction_id,
            p.predicted_at   AS predicted_at,
            rf.length_px     AS length_px,
            rf.confidence    AS confidence
        FROM root_features rf
        JOIN predictions p ON rf.prediction_id = p.id
        ORDER BY p.predicted_at ASC, rf.prediction_id ASC, rf.lane ASC
        """
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Initialise on import
# ---------------------------------------------------------------------------
init_db()
