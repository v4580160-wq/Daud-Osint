import sqlite3
import numpy as np
import os

def get_db_path():
    possible_paths = [
        '/storage/emulated/0/daud/daud_base.db',
        os.path.join(os.path.dirname(__file__), 'daud_base.db'),
        '/data/data/org.daud/files/daud_base.db'
    ]
    
    for path in possible_paths:
        dir_path = os.path.dirname(path)
        try:
            os.makedirs(dir_path, exist_ok=True)
            with open(os.path.join(dir_path, 'test.txt'), 'w') as f:
                f.write('test')
            os.remove(os.path.join(dir_path, 'test.txt'))
            return path
        except:
            continue
    
    return os.path.join(os.path.dirname(__file__), 'daud_base.db')

DB_PATH = get_db_path()

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS people
                 (id INTEGER PRIMARY KEY, name TEXT, social TEXT, vector BLOB, mean_val REAL)''')
    c.execute("CREATE INDEX IF NOT EXISTS idx_mean ON people(mean_val)")
    conn.commit()
    conn.close()
    print(f"Database initialized at: {DB_PATH}")

def add_person(name, social, vector):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    mean_val = float(np.mean(vector))
    c.execute("INSERT INTO people (name, social, vector, mean_val) VALUES (?, ?, ?, ?)",
              (name, social, vector.tobytes(), mean_val))
    conn.commit()
    conn.close()

def add_person_if_new(vector, name, social):
    if find_match(vector) == "UNKNOWN":
        add_person(name, social, vector)
        return True
    return False

def find_match(vector, threshold=0.6):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    mean_val = np.mean(vector)
    margin = 0.05
    
    c.execute("SELECT name, social, vector FROM people WHERE mean_val BETWEEN ? AND ?",
              (mean_val - margin, mean_val + margin))
    
    best = "UNKNOWN"
    best_sim = threshold
    
    for name, social, blob in c.fetchall():
        db_vec = np.frombuffer(blob, dtype=np.float32)
        sim = np.dot(vector, db_vec) / (np.linalg.norm(vector) * np.linalg.norm(db_vec))
        if sim > best_sim:
            best_sim = sim
            best = name
    
    conn.close()
    return best

def get_profile(name):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT name, social FROM people WHERE name = ? LIMIT 1", (name,))
    row = c.fetchone()
    conn.close()
    if row:
        return {"name": row[0], "social": row[1], "confidence": 85, "last_seen": "RECENT"}
    return {"name": name, "social": "UNKNOWN", "confidence": 0, "last_seen": "NEVER"}

init_db()