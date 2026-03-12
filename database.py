import oracledb
from fastapi import FastAPI, Depends

# Function to get a database connection
def get_db():
    conn = None
    try:
        # Updated connection parameters
        dsn_tns = oracledb.makedsn(
            "localhost",   # DB_HOST from your listener
            1521,             # DB_PORT from your listener
            service_name="XEPDB1"  # Service name from your listener
        )
        conn = oracledb.connect(
            user="yashpanchal",  # Your DB username
            password="symbiosis", # Your DB password
            dsn=dsn_tns
        )
        yield conn
    finally:
        if conn:
            conn.close()