"""
config.py — Application Configuration
Edit the DB_CONFIG section to match your MySQL setup.
"""

# ── MySQL connection settings ─────────────────────────────
DB_CONFIG = {
    "host":     "localhost",
    "port":     3306,
    "user":     "root",          # change to your MySQL username
    "password": "SIBEKO1234", 
    "database": "sti_ehealth",
}

# ── Flask settings ────────────────────────────────────────
SECRET_KEY  = "change-this-to-a-random-secret-key"
DEBUG       = True
PORT        = 5000

# ── Prescription settings ─────────────────────────────────
PRESCRIPTION_VALID_DAYS = 7   # how many days a prescription is valid
