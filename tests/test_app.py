"""Tests for the Flask app. Each test run works inside a temporary folder."""
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# 2 identical rows, 1 missing age and 1 outlier: 3 issues, 3 rows left
CSV = (b"name,age\n"
       b"john,30\njohn,30\nmary,\nbob,31\nzed,900\n")


@pytest.fixture(scope="module")
def app_module(tmp_path_factory):
    previous = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("app"))
    import app as module
    yield module
    module.scheduler.shutdown(wait=False)
    os.chdir(previous)


@pytest.fixture
def client(app_module):
    return app_module.app.test_client()


def upload(client, name="people.csv", data=CSV):
    return client.post("/", data={"file": (io.BytesIO(data), name)},
                       content_type="multipart/form-data")


def test_stats_come_from_the_real_cleaning(client):
    page = upload(client).get_data(as_text=True)
    assert 'id="row-count">3</span>' in page
    assert 'id="col-count">2</span>' in page
    assert 'id="cleaned-count">3</span>' in page
    assert "/download/processed_people.csv" in page
    assert "Math.floor(Math.random()" not in page


def test_download_returns_the_cleaned_csv(client):
    upload(client)
    response = client.get("/download/processed_people.csv")
    assert response.status_code == 200
    assert "attachment" in response.headers["Content-Disposition"]
    assert response.get_data(as_text=True).splitlines()[0] == "name,age"
    response.close()


def test_download_rejects_other_files(client):
    assert client.get("/download/scheduled_x.csv").status_code == 404
    assert client.get("/download/processed_missing.csv").status_code == 404


def test_job_history_is_saved(client):
    upload(client, "history.csv")
    jobs = client.get("/api/jobs").get_json()
    assert jobs[0]["filename"] == "history.csv"
    assert jobs[0]["original_rows"] == 5
    assert jobs[0]["processed_rows"] == 3
    assert client.get("/api/stats").get_json()["total_jobs"] >= 1


def test_schedule_page_and_job_creation(client, app_module):
    upload(client, "sched.csv")
    assert client.get("/schedule").status_code == 200

    form = {"job_name": "nightly", "file_path": "sched.csv", "schedule_pattern": "daily"}
    page = client.post("/schedule", data=form, follow_redirects=True).get_data(as_text=True)
    assert "Job scheduled successfully!" in page
    assert app_module.scheduler.get_job("nightly") is not None


@pytest.mark.parametrize("change", [
    {"file_path": "../app.py"},
    {"schedule_pattern": "sometimes"},
])
def test_schedule_rejects_bad_input(client, app_module, change):
    upload(client, "sched.csv")
    form = {"job_name": "bad", "file_path": "sched.csv", "schedule_pattern": "daily", **change}
    page = client.post("/schedule", data=form, follow_redirects=True).get_data(as_text=True)
    assert "Error scheduling job!" in page
    assert app_module.scheduler.get_job("bad") is None


@pytest.mark.parametrize("env, expected", [
    ({}, "False 127.0.0.1 from-random"),
    ({"FLASK_DEBUG": "1", "FLASK_HOST": "0.0.0.0", "SECRET_KEY": "abc"}, "True 0.0.0.0 abc"),
])
def test_server_settings_come_from_the_environment(tmp_path, env, expected):
    script = (
        "import flask, runpy, sys\n"
        "def fake_run(self, **kw):\n"
        "    key = self.secret_key if self.secret_key == 'abc' else 'from-random'\n"
        "    assert len(self.secret_key) in (3, 64)\n"
        "    print(kw['debug'], kw['host'], key)\n"
        "flask.Flask.run = fake_run\n"
        "runpy.run_path(sys.argv[1], run_name='__main__')\n"
    )
    clean = {k: v for k, v in os.environ.items()
             if k not in ("FLASK_DEBUG", "FLASK_HOST", "SECRET_KEY")}
    result = subprocess.run([sys.executable, "-c", script, str(ROOT / "app.py")],
                            cwd=tmp_path, env={**clean, **env},
                            capture_output=True, text=True, timeout=120)
    assert result.stdout.strip().splitlines()[-1] == expected, result.stderr
