"""SQLite del estudio: una conexión por hilo, WAL, esquema versionado."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from . import config

_local = threading.local()

ESQUEMA = """
CREATE TABLE IF NOT EXISTS trabajos (
    id         TEXT PRIMARY KEY,
    tipo       TEXT NOT NULL,
    estado     TEXT NOT NULL,
    progreso   INTEGER NOT NULL DEFAULT 0,
    mensaje    TEXT NOT NULL DEFAULT '',
    entrada    TEXT NOT NULL DEFAULT '{}',
    resultado  TEXT,
    error      TEXT,
    creado     TEXT NOT NULL,
    iniciado   TEXT,
    terminado  TEXT
);
CREATE INDEX IF NOT EXISTS idx_trabajos_estado ON trabajos(estado);
CREATE INDEX IF NOT EXISTS idx_trabajos_creado ON trabajos(creado DESC);

CREATE TABLE IF NOT EXISTS perfiles (
    id        TEXT PRIMARY KEY,
    nombre    TEXT NOT NULL,
    notas     TEXT NOT NULL DEFAULT '',
    creado    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS muestras (
    id        TEXT PRIMARY KEY,
    perfil    TEXT NOT NULL REFERENCES perfiles(id) ON DELETE CASCADE,
    fichero   TEXT NOT NULL,
    original  TEXT NOT NULL,
    analisis  TEXT NOT NULL DEFAULT '{}',
    veredicto TEXT NOT NULL DEFAULT '',
    creado    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_muestras_perfil ON muestras(perfil);

CREATE TABLE IF NOT EXISTS voces (
    id           TEXT PRIMARY KEY,
    nombre       TEXT NOT NULL,
    perfil       TEXT REFERENCES perfiles(id) ON DELETE SET NULL,
    modelo       TEXT NOT NULL,
    indice       TEXT NOT NULL DEFAULT '',
    epocas       INTEGER NOT NULL DEFAULT 0,
    minutos      REAL NOT NULL DEFAULT 0,
    sample_rate  INTEGER NOT NULL DEFAULT 40000,
    tono         TEXT NOT NULL DEFAULT '{}',
    estado       TEXT NOT NULL DEFAULT 'lista',
    creado       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_voces_perfil ON voces(perfil);
"""

# Columnas añadidas después de que la tabla existiera. `CREATE TABLE IF
# NOT EXISTS` no toca una tabla que ya está, así que las altas posteriores
# van aquí y se aplican una a una si faltan.
AÑADIDOS: tuple[tuple[str, str, str], ...] = (
    # El audio original de cada muestra se borraba en cuanto se
    # normalizaba a 24 kHz mono, que es lo que necesita Chatterbox.
    # Para entrenar una voz de canto eso no vale: hacen falta minutos, no
    # segundos, y la banda alta que 24 kHz ya no tiene. Así que ahora se
    # conserva tal cual llegó.
    ("muestras", "material", "TEXT NOT NULL DEFAULT ''"),
    # Qué trabajo está entrenando esta voz. Sin esto, cancelar un
    # entrenamiento que todavía no había empezado dejaba la voz marcada
    # como «entrenando» para siempre: la limpieza vivía en el manejador,
    # y a un trabajo pendiente el manejador no llega a ejecutarse nunca.
    ("voces", "trabajo", "TEXT NOT NULL DEFAULT ''"),
)


def conexion() -> sqlite3.Connection:
    """Conexión propia del hilo que llama. SQLite no las comparte bien."""
    con = getattr(_local, "con", None)
    if con is None:
        con = sqlite3.connect(config.BD, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA busy_timeout=30000")
        _local.con = con
    return con


@contextmanager
def transaccion() -> Iterator[sqlite3.Connection]:
    con = conexion()
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
    except Exception:
        con.execute("ROLLBACK")
        raise
    else:
        con.execute("COMMIT")


def iniciar() -> None:
    con = conexion()
    con.executescript(ESQUEMA)
    for tabla, columna, tipo in AÑADIDOS:
        existentes = {f["name"] for f in con.execute(f"PRAGMA table_info({tabla})")}
        if columna not in existentes:
            con.execute(f"ALTER TABLE {tabla} ADD COLUMN {columna} {tipo}")
