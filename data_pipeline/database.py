import sqlite3
import pandas as pd

# -----------------------------
# Read Cleaned CSV
# -----------------------------
df = pd.read_csv("books.csv")

# -----------------------------
# Connect to SQLite Database
# -----------------------------
conn = sqlite3.connect("books.db")
cursor = conn.cursor()

# Enable Foreign Key Support
cursor.execute("PRAGMA foreign_keys = ON")

# -----------------------------
# Drop Existing Tables
# -----------------------------
cursor.execute("DROP TABLE IF EXISTS books")
cursor.execute("DROP TABLE IF EXISTS categories")

# -----------------------------
# Create Categories Table
# -----------------------------
cursor.execute("""
CREATE TABLE categories(
    category_id INTEGER PRIMARY KEY AUTOINCREMENT,
    category_name TEXT UNIQUE NOT NULL
)
""")

# -----------------------------
# Create Books Table
# -----------------------------
cursor.execute("""
CREATE TABLE books(
    book_id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    price_gbp REAL NOT NULL,
    price_inr REAL NOT NULL,
    rating INTEGER NOT NULL,
    in_stock INTEGER NOT NULL,
    category_id INTEGER NOT NULL,

    FOREIGN KEY(category_id)
    REFERENCES categories(category_id)
)
""")

# -----------------------------
# Insert Categories
# -----------------------------
categories = sorted(df["category"].unique())

for category in categories:
    cursor.execute(
        "INSERT INTO categories(category_name) VALUES(?)",
        (category,)
    )

conn.commit()

# -----------------------------
# Get Category IDs
# -----------------------------
cursor.execute(
    "SELECT category_id, category_name FROM categories"
)

category_dict = {
    name: cid
    for cid, name in cursor.fetchall()
}

# -----------------------------
# Insert Books
# -----------------------------
for _, row in df.iterrows():

    cursor.execute("""
    INSERT INTO books(
        title,
        price_gbp,
        price_inr,
        rating,
        in_stock,
        category_id
    )
    VALUES(?,?,?,?,?,?)
    """,
    (
        row["title"],
        float(row["price_gbp"]),
        float(row["price_inr"]),
        int(row["rating"]),
        int(row["in_stock"]),
        category_dict[row["category"]]
    ))

conn.commit()

# -----------------------------
# Verify Records
# -----------------------------
cursor.execute("SELECT COUNT(*) FROM books")
book_count = cursor.fetchone()[0]

cursor.execute("SELECT COUNT(*) FROM categories")
category_count = cursor.fetchone()[0]

print("=" * 50)
print("DATABASE CREATED SUCCESSFULLY")
print("=" * 50)

print("Total Categories :", category_count)
print("Total Books      :", book_count)

print("\nCategories:")

cursor.execute("""
SELECT *
FROM categories
""")

for row in cursor.fetchall():
    print(row)

# -----------------------------
# Close Connection
# -----------------------------
conn.close()