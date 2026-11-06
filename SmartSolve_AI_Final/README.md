# SmartSolve AI — College Demonstration Project

SmartSolve AI is a Flask-based academic prototype for submitting, classifying,
prioritizing, and tracking civic/service complaints. It uses a small starter
machine-learning dataset (TF-IDF + Multinomial Naive Bayes) and SQLite.

> This is a college demonstration prototype. It does not automatically send
> complaints to government departments or notify public authorities.

## Project structure

```text
SmartSolve_AI_Final/
├── app.py
├── smartsolve.db
├── requirements.txt
├── README.md
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── submitted.html
│   ├── track.html
│   ├── login.html
│   └── dashboard.html
└── static/
    └── style.css
```

## Requirements

- Python 3.10 or newer recommended
- pip

## Run on Windows

1. Extract the ZIP file.
2. Open the extracted `SmartSolve_AI_Final` folder in VS Code.
3. Open a terminal in that folder.
4. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\activate
   ```

5. Install dependencies:

   ```powershell
   py -m pip install -r requirements.txt
   ```

6. Start the application:

   ```powershell
   py app.py
   ```

7. Open `http://127.0.0.1:5000` in your browser.

## Admin dashboard

Open `http://127.0.0.1:5000/admin/login`.

Demo credentials for the included starter database:

- Username: `admin`
- Password: `Admin@123`

Change the demo password before any deployment beyond a local classroom demonstration.

## Main workflow

1. Submit a complaint from the home page.
2. Save the generated tracking ID.
3. Use **Track complaint** to view its current status.
4. Sign in to the admin area.
5. Search/filter complaints and update a complaint's status.
6. Track the same ID again to see the updated status.

## Notes

- The included `smartsolve.db` contains the database supplied with the project.
- Keep the database file in the same folder as `app.py`.
- The application creates missing database tables automatically.
- The dashboard displays High and Urgent priority counts separately.
- The charts use Chart.js from a CDN, so chart rendering requires an internet connection.
- The Flask development server is intended for local testing, not public production hosting.
