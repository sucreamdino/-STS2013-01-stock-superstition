import sqlite3
import csv
from pathlib import Path
from datetime import datetime
import yfinance as yf

# ======== 경로 설정 ========
DIR_BASE = Path(__file__).resolve().parent

DIR_DATA_FINANCE = DIR_BASE / "Data" / "Finance"
DIR_DATA_PERSONAL = DIR_BASE / "Data" / "Personal"

DIR_DB_FINANCE = DIR_BASE / "Database" / "Finance"
DIR_DB_PERSONAL = DIR_BASE / "Database" / "Personal"

def get_db_path(market: str) -> Path:
    if market == "sp500":
        return DIR_DB_FINANCE / "sp500.db"
    elif market == "kospi" or market == "kospi200":
        return DIR_DB_FINANCE / "kospi200.db"
    else:
        raise ValueError

def create_table_if_not_exists(conn: sqlite3.Connection):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS stock_master (
            symbol TEXT PRIMARY KEY,
            shortname TEXT,
            sector TEXT,
            industry TEXT,
            summary TEXT,
            market_cap_rank INTEGER,
            return_5d REAL,
            return_60d REAL,
            beta REAL
        );
        """
    )
    conn.commit()


def load_csv_to_db(csv_path: Path, conn: sqlite3.Connection):
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for rank, row in enumerate(rows, start=1):
        conn.execute(
            """
            INSERT OR REPLACE INTO stock_master
                (symbol, shortname, sector, industry, summary, market_cap_rank)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                row.get("Symbol"),
                row.get("Shortname"),
                row.get("Sector"),
                row.get("Industry"),
                row.get("Longbusinesssummary"),
                rank,
            ),
        )
    conn.commit()


def update_from_yahoo(conn: sqlite3.Connection, market: str):
    cur = conn.execute("SELECT symbol FROM stock_master")
    symbols = [row[0] for row in cur.fetchall()]

    for symbol in symbols:
        ysym = f"{symbol}.KS" if market.lower().startswith("kospi") else symbol

        try:
            ticker = yf.Ticker(ysym)
            info = ticker.info
        except Exception:
            continue

        beta = info.get("beta")

        # 수익률 계산
        return_5d, return_60d = None, None
        try:
            hist = ticker.history(period="3mo")
            if len(hist) >= 60:
                close_today = hist["Close"].iloc[-1]
                close_5d = hist["Close"].iloc[-5]
                close_60d = hist["Close"].iloc[-60]
                if close_5d > 0 and close_60d > 0:
                    return_5d = (close_today - close_5d) / close_5d
                    return_60d = (close_today - close_60d) / close_60d
        except Exception:
            pass

        conn.execute(
            """
            UPDATE stock_master
            SET beta = COALESCE(?, beta),
                return_5d = COALESCE(?, return_5d),
                return_60d = COALESCE(?, return_60d)
            WHERE symbol = ?
            """,
            (beta, return_5d, return_60d, symbol),
        )
    conn.commit()


def initialize_finance():
    markets = {
        "sp500": "sp500_companies.csv",
        "kospi200": "kospi200_companies.csv",
    }

    for market, csv_name in markets.items():
        csv_path = DIR_DATA_FINANCE / csv_name
        db_path = get_db_path(market)

        with sqlite3.connect(db_path) as conn:
            create_table_if_not_exists(conn)
            load_csv_to_db(csv_path, conn)
            print(f"[{market}] CSV 업로드 완료")

            try:
                update_from_yahoo(conn, market)
                print(f"[{market}] YahooFinance 데이터 갱신 완료")
            except Exception as e:
                print(f"[{market}] YahooFinance 갱신 실패: {e}")

        print(f"[{market}] DB 초기화 완료")


# ======== Personal DB ========
def get_dream_db_path() -> Path:
    return DIR_DB_PERSONAL / "dream.db"


def get_superstition_db_path() -> Path:
    return DIR_DB_PERSONAL / "superstition.db"


def create_dream_table_if_not_exists(conn: sqlite3.Connection):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dream (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dream_key TEXT,
            dream_interpretation TEXT,
            dream_financial_meaning TEXT
        );
        """
    )
    conn.commit()


def create_superstition_table_if_not_exists(conn: sqlite3.Connection):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS superstition (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            superstition_key TEXT,
            superstition_interpretation TEXT,
            superstition_financial_meaning TEXT,
            superstition_country TEXT
        );
        """
    )
    conn.commit()


def load_dream_csv(conn: sqlite3.Connection, csv_path: Path):
    if not csv_path.exists():
        print("dream.csv 없음 — 스킵")
        return

    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            conn.execute(
                """
                INSERT INTO dream (dream_key, dream_interpretation, dream_financial_meaning)
                VALUES (?, ?, ?)
                """,
                (
                    row.get("dream"),
                    row.get("interpretation"),
                    row.get("financial_meaning"),
                ),
            )
    conn.commit()


def load_superstition_csv(conn: sqlite3.Connection, csv_path: Path):
    if not csv_path.exists():
        print("superstition.csv 없음 — 스킵")
        return

    with csv_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            conn.execute(
                """
                INSERT INTO superstition
                    (superstition_key, superstition_interpretation,
                     superstition_financial_meaning, superstition_country)
                VALUES (?, ?, ?, ?)
                """,
                (
                    row.get("key"),
                    row.get("interpretation"),
                    row.get("financial_meaning"),
                    row.get("country"),
                ),
            )
    conn.commit()


def initialize_personal():
    dream_db = get_dream_db_path()
    superstition_db = get_superstition_db_path()

    conn_dream = sqlite3.connect(dream_db)
    conn_super = sqlite3.connect(superstition_db)

    create_dream_table_if_not_exists(conn_dream)
    create_superstition_table_if_not_exists(conn_super)

    load_dream_csv(conn_dream, DIR_DATA_PERSONAL / "dream.csv")
    load_superstition_csv(conn_super, DIR_DATA_PERSONAL / "superstition.csv")

    conn_dream.close()
    conn_super.close()
    print("[PERSONAL] 꿈 / 미신 DB 초기화 완료")


# ======== MAIN ========
if __name__ == "__main__":
    initialize_finance()
    initialize_personal()
    print("Finance + Personal DB initialization complete")
