import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH  = os.path.join(BASE_DIR, "medicine.db")


def init_database():
    conn   = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS medicines (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            disease_name TEXT    UNIQUE NOT NULL,
            medicine     TEXT,
            dosage       TEXT,
            usage        TEXT
        )
    """)

    data = [
        # Legacy entries
        ("Anthracnose",     "Copper Oxychloride", "2g per liter", "Spray every 10 days"),
        ("Powdery_Mildew",  "Sulfur Fungicide",   "3g per liter", "Spray weekly"),
        ("Bacterial_Canker","Streptomycin",        "1g per liter", "Spray twice weekly"),
        ("Healthy",         "No medicine needed",  "-",            "Plant is healthy"),

        # Safety fallback
        ("Invalid", "N/A", "-", "Not a mango image. Please upload a mango fruit or leaf photo."),

        # Fruit diseases
        ("Fruit_Alternaria",
         "Azoxystrobin 25% SC", "1 ml per litre",
         "Spray every 10 days from fruit development. Apply morning or evening. Repeat after rain."),

        ("Fruit_Anthracnose",
         "Mancozeb 75% WP", "2 g per litre",
         "Spray every 7 days during humid weather. Start at flowering. Cover full fruit surface."),

        ("Fruit_Black Mould Rot",
         "Carbendazim 50% WP", "1 g per litre",
         "Post-harvest dip treatment. Soak fruits 5 minutes then dry before storage."),

        ("Fruit_Healthy",
         "No treatment needed", "-",
         "Fruit is healthy. Maintain orchard hygiene and monitor regularly."),

        ("Fruit_Stem and Rot",
         "Carbendazim 50% WP", "1 g per litre",
         "Dip fruits after harvest. Spray stem-end before packaging. Store in cool dry conditions."),

        # Leaf diseases
        ("Leaf_Anthracnose",
         "Chlorothalonil 75% WP", "2 g per litre",
         "Spray every 7 days in wet season. Cover both leaf surfaces. Avoid midday heat."),

        ("Leaf_Bacterial Canker",
         "Copper Oxychloride 50% WP", "2.5 g per litre",
         "Spray every 10 days. Prune infected branches. Disinfect tools between cuts."),

        ("Leaf_Cutting Weevil",
         "Imidacloprid 17.8% SL", "0.5 ml per litre",
         "Spray on affected leaves and soil. Repeat every 14 days. Remove fallen leaves."),

        ("Leaf_Die Back",
         "Carbendazim 50% WP + Copper Oxychloride 50% WP",
         "Carbendazim 1 g/L + Copper Oxychloride 2 g/L",
         "Prune 15 cm below diseased area. Apply paste on cut ends. Spray tree every 10 days."),

        ("Leaf_Gall Midge",
         "Dimethoate 30% EC", "1 ml per litre",
         "Spray on new flush growth in evening. Repeat every 10 to 14 days during infestation."),

        ("Leaf_Healthy",
         "No treatment needed", "-",
         "Leaves are healthy. Monitor regularly for early disease signs."),

        ("Leaf_Powdery Mildew",
         "Wettable Sulfur 80% WP", "3 g per litre",
         "Spray weekly in cool dry weather. Do not apply above 35 degrees C. Cover both surfaces."),

        ("Leaf_Sooty Mould",
         "Neem Oil 1500 ppm EC + Imidacloprid 17.8% SL",
         "Neem Oil 5 ml/L + Imidacloprid 0.5 ml/L",
         "Control insects with Imidacloprid first, then spray Neem Oil to remove mould. Repeat every 10 days."),
    ]

    cursor.executemany(
        "INSERT OR REPLACE INTO medicines (disease_name, medicine, dosage, usage) VALUES (?, ?, ?, ?)",
        data,
    )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_database()
    print("Database initialised successfully.")
