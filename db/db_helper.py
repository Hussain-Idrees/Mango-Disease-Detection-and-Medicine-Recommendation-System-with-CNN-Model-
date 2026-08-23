import sqlite3
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "medicine.db")

def get_medicine(disease_name):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT medicine, dosage, usage FROM medicines WHERE disease_name=?", (disease_name,))
    result = cursor.fetchone()

    conn.close()

    if result:
        return {
            "medicine": result[0],
            "dosage": result[1],
            "usage": result[2]
        }
    else:
        return {
            "medicine": "Not Found",
            "dosage": "-",
            "usage": "-"
        }