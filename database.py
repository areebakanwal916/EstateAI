
import sqlite3
from pathlib import Path


# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "estateai_demo_restored.sqlite"


# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


# ==========================================
# 3. DATABASE STATISTICS
# ==========================================

def get_dataset_stats():

    connection = get_connection()

    try:
        tables = [
            "properties",
            "communities",
            "agents",
            "developers",
            "faqs"
        ]

        stats = {}

        for table in tables:
            result = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()

            stats[table] = result[0]

        return stats

    finally:
        connection.close()


# ==========================================
# 4. PROPERTY SEARCH ENGINE
# ==========================================

def search_properties(
    purpose=None,
    location=None,
    property_type=None,
    bedrooms=None,
    min_price=None,
    max_price=None,
    furnishing=None,
    listing_status=None,
    min_area=None,
    max_area=None,
    limit=10
):

    connection = get_connection()

    try:

        query = """
            SELECT *
            FROM properties
            WHERE 1 = 1
        """

        parameters = []

        if purpose:
            query += " AND LOWER(purpose) = LOWER(?)"
            parameters.append(purpose)

        if location:
            query += """
                AND (
                    LOWER(community_name) LIKE LOWER(?)
                    OR LOWER(district) LIKE LOWER(?)
                )
            """

            location_search = f"%{location}%"
            parameters.extend([location_search, location_search])

        if property_type:
            query += " AND LOWER(property_type) = LOWER(?)"
            parameters.append(property_type)

        if bedrooms is not None:
            query += " AND CAST(bedrooms AS INTEGER) = ?"
            parameters.append(int(bedrooms))

        if min_price is not None:
            query += " AND CAST(price_aed AS REAL) >= ?"
            parameters.append(float(min_price))

        if max_price is not None:
            query += " AND CAST(price_aed AS REAL) <= ?"
            parameters.append(float(max_price))

        if furnishing:
            query += " AND LOWER(furnishing) = LOWER(?)"
            parameters.append(furnishing)

        if listing_status:
            query += " AND LOWER(listing_status) = LOWER(?)"
            parameters.append(listing_status)

        if min_area is not None:
            query += " AND CAST(area_sqft AS REAL) >= ?"
            parameters.append(float(min_area))

        if max_area is not None:
            query += " AND CAST(area_sqft AS REAL) <= ?"
            parameters.append(float(max_area))

        query += " ORDER BY CAST(price_aed AS REAL) ASC LIMIT ?"

        parameters.append(max(1, min(int(limit), 100)))

        results = connection.execute(
            query,
            parameters
        ).fetchall()

        return [dict(row) for row in results]

    finally:
        connection.close()


# ==========================================
# 5. PROPERTY DETAILS
# ==========================================

def get_property_by_id(property_id):

    connection = get_connection()

    try:

        result = connection.execute(
            """
            SELECT *
            FROM properties
            WHERE property_id = ?
            """,
            (property_id,)
        ).fetchone()

        return dict(result) if result else None

    finally:
        connection.close()


# ==========================================
# 6. FAQ SEARCH
# ==========================================

def search_faqs(keyword=None):

    connection = get_connection()

    try:

        if not keyword:
            results = connection.execute(
                "SELECT * FROM faqs LIMIT 20"
            ).fetchall()

        else:
            search_term = f"%{keyword}%"

            results = connection.execute(
                """
                SELECT *
                FROM faqs
                WHERE question LIKE ?
                   OR answer LIKE ?
                LIMIT 20
                """,
                (search_term, search_term)
            ).fetchall()

        return [dict(row) for row in results]

    finally:
        connection.close()
