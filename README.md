# Machine Data Management and Local Risk Prediction

## Technologies
Python, Flask, SQLite, scikit-learn (Random Forest), HTML and JavaScript.

## Setup and run
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python ml/model.py              # trains and saves the model
    python app.py                   # open http://127.0.0.1:5000

The database is created automatically with the four starting fields.
The ML component runs locally inside the Flask process, so no second service
is needed. If the saved model is missing, it is trained on first prediction.
No cloud AI service or external API is used.

## Architecture
    Web UI (static/index.html)
      -> REST API (app.py)
      -> SQLite (field definitions and machine data)
      -> ML model (ml/model.py)
      -> risk level back to the UI

## Dynamic fields
The `fields` table stores each field's name, type, required flag and options.
Each machine's values are stored as JSON keyed by field ID. The form, table and
validation are all generated from the field definitions, so adding a field needs
no code or schema change.

## The Humidity scenario
- Handling: add Humidity (Number) in the UI. It appears in the form and table at
  once. Existing records show it blank; if it is required, they need a value
  the next time they are edited.
- Can the current model use it? No. It was trained on Temperature, Pressure and
  Vibration only, so predictions ignore Humidity.
- To use it later: collect Humidity readings with risk labels, add it as a model
  feature, retrain and evaluate the model, pass the value from `app.py`, and
  decide how to treat records without it.

## Limitations
- The training data and risk rule are synthetic, so results are illustrative only.
- The model finds its inputs by field name. Deleting one of them disables prediction
  until a field with the same name and a compatible type is added.
- No authentication; intended for local use.
