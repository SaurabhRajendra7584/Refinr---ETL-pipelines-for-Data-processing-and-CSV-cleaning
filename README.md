# Refinr: CSV Cleaning and ETL Web App

[![CI](https://github.com/SaurabhRajendra7584/Refinr---ETL-pipelines-for-Data-processing-and-CSV-cleaning/actions/workflows/ci.yml/badge.svg)](https://github.com/SaurabhRajendra7584/Refinr---ETL-pipelines-for-Data-processing-and-CSV-cleaning/actions/workflows/ci.yml)

#### Developed & Owned by: **Saurabh Rajendra**

A Flask web app that takes a dataset upload, cleans it with Pandas, saves the result and loads it into a local SQLite database.

The previously hosted demo is offline, so run it locally using the steps below.

---

## Project Overview

- Upload a CSV, Excel (`.xlsx`) or JSON file through the web page (16 MB limit)
- Clean it automatically:
  - fill missing values (median for numeric columns, most frequent value for text)
  - remove duplicate rows
  - remove numeric outliers with the IQR method
  - convert text columns that hold numbers or dates
  - trim text, title-case `name` columns and strip punctuation from text
  - drop rows with dates before 1900 or more than a year in the future
- Save the cleaned file to `processed/` as `processed_<original name>.csv` and offer it as a download
- Show the row count, column count and number of issues fixed (missing values filled, plus duplicate and outlier rows removed)
- Load the cleaned rows into SQLite (`etl_pipeline.db`)
- Keep a job history, available at `/api/jobs` and `/api/stats`
- Preview the first 100 cleaned rows in the browser
- Schedule daily, weekly or cron-style cleaning of an uploaded CSV at `/schedule`

Cleaning is destructive by design (rows and punctuation are removed), so keep your original file.

---

## Tech Stack

| Layer          | Technology |
| -------------- | ---------- |
| Backend        | Python, Flask |
| ETL processing | Pandas, NumPy, scikit-learn (in `etl/`) |
| Database       | SQLite, SQLAlchemy |
| Scheduling     | APScheduler |
| Charts         | Plotly |
| Tests and CI   | pytest, GitHub Actions |

---

## Project Structure

```text
.
├── app.py             # Flask app: routes, cleaning, SQLite, scheduling code
├── config.py          # Config class (not used by app.py yet)
├── etl/
│   ├── extract.py     # CSV, Excel and JSON readers
│   ├── transform.py   # Missing values, outliers, encoding, scaling, dtypes
│   ├── load.py        # Save to CSV or a database
│   └── config.yaml    # Sample settings (no script reads it yet)
├── utils/             # Logger and file parser
├── templates/         # HTML pages
├── static/css/        # Styles
├── tests/             # Tests for etl/
└── requirements.txt
```

`etl/` is a set of standalone, tested functions. The web app currently uses its own `DataCleaner` class in `app.py` and does not call them.

---

## Setup

Requires Python 3.11 or newer. No database server is needed.

```bash
git clone https://github.com/SaurabhRajendra7584/Refinr---ETL-pipelines-for-Data-processing-and-CSV-cleaning.git
cd Refinr---ETL-pipelines-for-Data-processing-and-CSV-cleaning

python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000/`.

### Configuration

Optional environment variables:

| Variable      | Default | Purpose |
| ------------- | ------- | ------- |
| `SECRET_KEY`  | random on each start | Flask session signing key |
| `FLASK_DEBUG` | off | Set to `1` to enable debug mode (never on a public server) |
| `FLASK_HOST`  | `127.0.0.1` | Set to `0.0.0.0` to accept connections from other machines |
| `PORT`        | `5000` | Port to listen on |

The app has no user accounts, so do not expose it to untrusted users.

## Tests

```bash
pip install pytest
pytest
```

The tests cover the functions in `etl/` and the web app's upload, download, job history, scheduling and server settings. GitHub Actions runs them on every push to `main` and on pull requests.

---

## Known Limitations

- Plotly charts are generated in the backend but not shown on the results page.
- Scheduled jobs are kept in memory and are lost when the app restarts.
- Email notifications for scheduled jobs need real SMTP settings in `app.py`; with the placeholders, sending fails and is logged.

---

## Future Enhancements

- Show the charts on the results page
- Make the web app use the `etl/` functions
- User authentication
- Parquet support
- Real-time monitoring dashboard

---

## Screenshots

![image](https://github.com/user-attachments/assets/68a59b79-959d-45a3-97fa-0a22a029168b)
![image](https://github.com/user-attachments/assets/928f82bb-6561-456e-af89-94c43d0d4b5a)
![image](https://github.com/user-attachments/assets/22fdbb25-5e82-472d-b0ad-901fa729693a)

---

## Developed By

**Saurabh Rajendra**

- GitHub: [@SaurabhRajendra7584](https://github.com/SaurabhRajendra7584)
- Portfolio: [saurabhrajendra7584.github.io](https://saurabhrajendra7584.github.io/)
- LinkedIn: [saurabhrajendradubey](https://www.linkedin.com/in/saurabhrajendradubey)

> This project was developed as part of my personal journey to learn end-to-end data engineering: web app, ETL, automation and database integration.

## License

[MIT License](LICENSE)
