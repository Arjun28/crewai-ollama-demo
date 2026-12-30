
import sqlite3
from datetime import datetime


DATABASE = "study_memory.db"


# --------------------------------
# 1. Create database and table
# --------------------------------

def initialize_memory():

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS study_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# --------------------------------
# 2. Save study information
# --------------------------------

def save_memory(topic, question, answer):

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO study_history
        (topic, question, answer, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        topic,
        question,
        answer,
        datetime.now().isoformat(timespec="seconds")
    ))

    connection.commit()
    connection.close()


# --------------------------------
# 3. Retrieve recent memories
# --------------------------------

def get_recent_memories(limit=5):

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT topic, question, answer, created_at
        FROM study_history
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    memories = cursor.fetchall()

    connection.close()

    return memories


# --------------------------------
# 4. Search previous study topics
# --------------------------------

def search_memories(keyword):

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT topic, question, answer, created_at
        FROM study_history
        WHERE topic LIKE ? OR question LIKE ?
        ORDER BY id DESC
        LIMIT 10
    """, (
        f"%{keyword}%",
        f"%{keyword}%"
    ))

    memories = cursor.fetchall()

    connection.close()

    return memories


# --------------------------------
# 5. Initialize database
# --------------------------------

initialize_memory()
