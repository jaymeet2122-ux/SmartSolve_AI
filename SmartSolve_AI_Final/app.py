import os
import re
import sqlite3
from datetime import datetime
from functools import wraps

from flask import Flask, render_template, request, redirect, url_for, flash, session, abort
from werkzeug.security import check_password_hash, generate_password_hash
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "smartsolve.db")

app = Flask(__name__)
app.secret_key = os.environ.get("SMARTSOLVE_SECRET", "change-this-secret-before-deployment")

# Small, transparent starter dataset. Expand it with locally relevant examples.
TRAINING_DATA = [
    ("water leaking from the main pipeline", "Water Supply"),
    ("no water supply in our area", "Water Supply"),
    ("dirty water coming from the tap", "Water Supply"),
    ("water tank is overflowing", "Water Supply"),
    ("pipeline is broken and water is wasted", "Water Supply"),
    ("there is no electricity since morning", "Electricity"),
    ("frequent power cuts in our society", "Electricity"),
    ("electric pole wire is sparking", "Electricity"),
    ("street transformer is not working", "Electricity"),
    ("voltage is very low at home", "Electricity"),
    ("large pothole on the road", "Roads"),
    ("road is damaged near the school", "Roads"),
    ("traffic signal is not working", "Roads"),
    ("footpath is broken and unsafe", "Roads"),
    ("road repair is needed", "Roads"),
    ("garbage has not been collected", "Garbage"),
    ("dustbin is overflowing", "Garbage"),
    ("waste is dumped on the roadside", "Garbage"),
    ("bad smell from uncollected rubbish", "Garbage"),
    ("garbage truck did not arrive", "Garbage"),
    ("internet connection is down", "Internet"),
    ("broadband is very slow", "Internet"),
    ("wifi is not working in my area", "Internet"),
    ("network connectivity problem", "Internet"),
    ("fiber cable is damaged", "Internet"),
    ("street light is not working", "Street Lighting"),
    ("streetlights are off at night", "Street Lighting"),
    ("dark road because lamp post light failed", "Street Lighting"),
    ("drain is blocked and overflowing", "Drainage"),
    ("sewage water is on the street", "Drainage"),
    ("blocked drainage near my house", "Drainage"),
    ("manhole is overflowing", "Drainage"),
]

MODEL = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
    ("classifier", MultinomialNB(alpha=0.3)),
])
MODEL.fit([x[0] for x in TRAINING_DATA], [x[1] for x in TRAINING_DATA])

DEPARTMENTS = {
    "Water Supply": "Municipal Water Supply Department",
    "Electricity": "Electricity Distribution Department",
    "Roads": "Municipal Roads Department",
    "Garbage": "Solid Waste Management Department",
    "Internet": "Internet Service Provider / Network Support",
    "Street Lighting": "Municipal Street Lighting Department",
    "Drainage": "Drainage and Sewerage Department",
    "Other": "General Municipal Helpdesk",
}

SUGGESTIONS = {
    "Water Supply": "Record the exact location and report the leakage or supply issue to the local water department.",
    "Electricity": "Keep away from damaged electrical equipment and report the fault to the electricity provider.",
    "Roads": "Share the nearest landmark and a clear location so the roads team can inspect the damage.",
    "Garbage": "Mention the collection point and how long the waste has remained uncollected.",
    "Internet": "Note the service provider, affected area and approximate time the connection problem began.",
    "Street Lighting": "Provide the pole number or nearest landmark and report the non-working streetlight.",
    "Drainage": "Avoid contact with sewage water and report the affected location to the drainage department.",
    "Other": "Provide a clear description and location to the relevant local helpdesk.",
}

URGENT_TERMS = [
    "fire", "sparking", "electric shock", "exposed wire", "gas leak",
    "sewage overflow", "sewage is overflowing", "sewage spillage", "overflowing on the road", "flooding", "accident", "danger", "emergency",
]
HIGH_TERMS = ["no water", "power cut", "blocked", "overflow", "large pothole", "unsafe", "outage"]

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tracking_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                location TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL,
                priority TEXT NOT NULL,
                department TEXT NOT NULL,
                suggestion TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Submitted',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)
        admin = conn.execute("SELECT id FROM admins WHERE username = ?", ("admin",)).fetchone()
        if not admin:
            # Demo credentials: admin / Admin@123. Change before any public deployment.
            conn.execute(
                "INSERT INTO admins (username, password_hash) VALUES (?, ?)",
                ("admin", generate_password_hash(os.environ.get("SMARTSOLVE_ADMIN_PASSWORD", "Admin@123")))
            )

def classify_complaint(description):
    probabilities = MODEL.predict_proba([description])[0]
    classes = MODEL.classes_
    best_index = probabilities.argmax()
    category = classes[best_index]
    confidence = float(probabilities[best_index])

    # Low-confidence predictions go to manual review instead of pretending certainty.
    if confidence < 0.30:
        category = "Other"
    return category, confidence

def detect_priority(description):
    text = description.lower()
    if any(term in text for term in URGENT_TERMS):
        return "Urgent"
    if any(term in text for term in HIGH_TERMS):
        return "High"
    return "Normal"

def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin_id"):
            flash("Please log in to access the admin dashboard.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/submit", methods=["POST"])
def submit():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip()
    location = request.form.get("location", "").strip()
    description = request.form.get("description", "").strip()

    if not all([name, email, location, description]):
        flash("Please complete every field.", "danger")
        return redirect(url_for("index"))
    if len(description) < 12:
        flash("Please provide a little more detail (at least 12 characters).", "danger")
        return redirect(url_for("index"))
    if len(description) > 1500:
        flash("Please keep the complaint under 1,500 characters.", "danger")
        return redirect(url_for("index"))

    category, confidence = classify_complaint(description)
    priority = detect_priority(description)
    department = DEPARTMENTS.get(category, DEPARTMENTS["Other"])
    suggestion = SUGGESTIONS.get(category, SUGGESTIONS["Other"])
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tracking_id = "SS-" + datetime.now().strftime("%y%m%d%H%M%S") + str(os.urandom(2).hex()).upper()

    with get_db() as conn:
        conn.execute("""
            INSERT INTO complaints
            (tracking_id, name, email, location, description, category, confidence,
             priority, department, suggestion, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Submitted', ?, ?)
        """, (tracking_id, name, email, location, description, category,
              confidence, priority, department, suggestion, now, now))

    return render_template("submitted.html", tracking_id=tracking_id, category=category,
                           confidence=confidence, priority=priority, department=department,
                           suggestion=suggestion)

@app.route("/track", methods=["GET", "POST"])
def track():
    complaint = None
    if request.method == "POST":
        tracking_id = request.form.get("tracking_id", "").strip().upper()
        with get_db() as conn:
            complaint = conn.execute(
                "SELECT tracking_id, category, priority, department, status, created_at, updated_at "
                "FROM complaints WHERE tracking_id = ?", (tracking_id,)
            ).fetchone()
        if not complaint:
            flash("No complaint found. Please check the tracking ID.", "danger")
    return render_template("track.html", complaint=complaint)

@app.route("/admin/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_db() as conn:
            admin = conn.execute("SELECT * FROM admins WHERE username = ?", (username,)).fetchone()
        if admin and check_password_hash(admin["password_hash"], password):
            session.clear()
            session["admin_id"] = admin["id"]
            session["admin_username"] = admin["username"]
            return redirect(url_for("dashboard"))
        flash("Incorrect username or password.", "danger")
    return render_template("login.html")

@app.route("/admin/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("index"))

@app.route("/admin")
@login_required
def dashboard():
    with get_db() as conn:
        complaints = conn.execute("SELECT * FROM complaints ORDER BY created_at DESC").fetchall()
        total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
        # Keep High and Urgent as separate priority levels on the dashboard.
        high = conn.execute("SELECT COUNT(*) FROM complaints WHERE priority = 'High'").fetchone()[0]
        urgent = conn.execute("SELECT COUNT(*) FROM complaints WHERE priority = 'Urgent'").fetchone()[0]
        open_count = conn.execute(
            "SELECT COUNT(*) FROM complaints WHERE status NOT IN ('Resolved', 'Rejected')"
        ).fetchone()[0]
        resolved = conn.execute("SELECT COUNT(*) FROM complaints WHERE status = 'Resolved'").fetchone()[0]
        categories = conn.execute(
            "SELECT category, COUNT(*) AS count FROM complaints GROUP BY category ORDER BY count DESC"
        ).fetchall()
        statuses = conn.execute(
            "SELECT status, COUNT(*) AS count FROM complaints GROUP BY status"
        ).fetchall()
    return render_template("dashboard.html", complaints=complaints, total=total,
                           high=high, urgent=urgent, open_count=open_count, resolved=resolved,
                           categories=categories, statuses=statuses)

@app.route("/admin/update/<int:complaint_id>", methods=["POST"])
@login_required
def update_status(complaint_id):
    status = request.form.get("status", "")
    allowed = {"Submitted", "Under Review", "In Progress", "Resolved", "Rejected"}
    if status not in allowed:
        abort(400)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_db() as conn:
        conn.execute(
            "UPDATE complaints SET status = ?, updated_at = ? WHERE id = ?",
            (status, now, complaint_id)
        )
    flash("Complaint status updated.", "success")
    return redirect(url_for("dashboard"))

@app.route("/health")
def health():
    return {"status": "ok", "model": "TF-IDF + MultinomialNB"}

init_db()

if __name__ == "__main__":
    app.run(debug=True)
