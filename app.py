import json
import math
import os
import sqlite3

from flask import Flask, g, jsonify, request

from ml.model import VIBRATION, predict

app = Flask(__name__, static_url_path="/static")
app.config["DB"] = os.path.join(os.path.dirname(__file__), "machines.db")
MODEL_INPUTS = ["temperature", "pressure", "vibration"]


def db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DB"])
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    if "db" in g:
        g.db.close()


def init_db():
    con = sqlite3.connect(app.config["DB"])
    con.executescript("""
    CREATE TABLE IF NOT EXISTS fields (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE COLLATE NOCASE,
        type TEXT NOT NULL,
        required INTEGER NOT NULL,
        options TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS machines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        data TEXT NOT NULL);
    """)
    if not con.execute("SELECT 1 FROM fields").fetchone():
        con.executemany(
            "INSERT INTO fields (name, type, required, options) VALUES (?,?,?,?)",
            [("Machine Name", "text", 1, "[]"),
             ("Temperature", "number", 1, "[]"),
             ("Pressure", "number", 1, "[]"),
             ("Vibration", "dropdown", 1, '["Low","Medium","High"]')])
    con.commit()
    con.close()


def error(message, code=400):
    return jsonify(error=message), code


def body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def get_fields():
    rows = db().execute("SELECT * FROM fields ORDER BY id")
    return [dict(r, required=bool(r["required"]), options=json.loads(r["options"]))
            for r in rows]


def clean(values):
    """Validate submitted values against the configured fields."""
    out = {}
    for f in get_fields():
        key, name = str(f["id"]), f["name"]
        value = str(values.get(key, "")).strip()
        if not value:
            if f["required"]:
                raise ValueError(f"{name} is required")
            continue
        if f["type"] == "number":
            try:
                value = float(value)
            except ValueError:
                raise ValueError(f"{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a number")
        elif f["type"] == "dropdown" and value not in f["options"]:
            raise ValueError(f"{name} has an invalid option")
        out[key] = value
    return out


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/fields")
def list_fields():
    return jsonify(get_fields())


@app.post("/api/fields")
def add_field():
    d = body()
    name = str(d.get("name", "")).strip()
    kind = d.get("type")
    options = []
    if not name or kind not in ("text", "number", "dropdown"):
        return error("Enter a field name and a valid type")
    if kind == "dropdown":
        options = list(dict.fromkeys(
            o.strip() for o in str(d.get("options", "")).split(",") if o.strip()))
        if not options:
            return error("A dropdown needs at least one option")
    try:
        db().execute(
            "INSERT INTO fields (name, type, required, options) VALUES (?,?,?,?)",
            (name, kind, bool(d.get("required")), json.dumps(options)))
        db().commit()
    except sqlite3.IntegrityError:
        return error("A field with that name already exists")
    return jsonify(ok=True), 201


@app.delete("/api/fields/<int:field_id>")
def delete_field(field_id):
    db().execute("DELETE FROM fields WHERE id=?", (field_id,))
    db().commit()
    return jsonify(ok=True)


@app.get("/api/machines")
def list_machines():
    rows = db().execute("SELECT * FROM machines ORDER BY id")
    return jsonify([{"id": r["id"], "data": json.loads(r["data"])} for r in rows])


@app.post("/api/machines")
@app.put("/api/machines/<int:machine_id>")
def save_machine(machine_id=None):
    try:
        data = json.dumps(clean(body()))
    except ValueError as e:
        return error(str(e))
    if machine_id is None:
        machine_id = db().execute(
            "INSERT INTO machines (data) VALUES (?)", (data,)).lastrowid
    elif not db().execute("UPDATE machines SET data=? WHERE id=?",
                          (data, machine_id)).rowcount:
        return error("Machine not found", 404)
    db().commit()
    return jsonify(id=machine_id)


@app.delete("/api/machines/<int:machine_id>")
def delete_machine(machine_id):
    db().execute("DELETE FROM machines WHERE id=?", (machine_id,))
    db().commit()
    return jsonify(ok=True)


@app.post("/api/machines/<int:machine_id>/predict")
def predict_risk(machine_id):
    row = db().execute("SELECT data FROM machines WHERE id=?",
                       (machine_id,)).fetchone()
    if not row:
        return error("Machine not found", 404)
    data = json.loads(row["data"])
    by_name = {f["name"].lower(): data.get(str(f["id"])) for f in get_fields()}
    t, p, v = (by_name.get(n) for n in MODEL_INPUTS)
    if not isinstance(t, float) or not isinstance(p, float) \
            or str(v).lower() not in VIBRATION:
        return error("Prediction needs numeric Temperature and Pressure, "
                     "and Vibration set to Low, Medium or High")
    return jsonify(risk=predict(t, p, v))


init_db()

if __name__ == "__main__":
    app.run(port=5000)
