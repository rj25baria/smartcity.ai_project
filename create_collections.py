from pymongo import MongoClient

# Match testmongodb.py (works reliably)
MONGO_URI = "mongodb+srv://ranjanbaria25_db_user:k1PDdMHsA2dAmqeA@smartcity.rocpzht.mongodb.net/?appName=smartcity"

DB_NAME = "smartcity_ai"

# Default collections (safe baseline). You can rename/adjust later if your app uses different names.
DEFAULT_COLLECTIONS = [
    "detections",
    "alerts",
    "cameras",
    "users",
    "reports",
    "chat_history",
    "system_logs",
    "rag_documents"
]


def create_collections(client, db_name: str, collection_names: list[str]) -> None:
    db = client[db_name]

    created = []
    already_existed = []

    for name in collection_names:
        try:
            db.create_collection(name)
            created.append(name)
        except Exception as e:
            # If collection exists, MongoDB raises a generic error.
            # We treat "already exists" as a success.
            msg = str(e).lower()
            if "already" in msg and "collection" in msg:
                already_existed.append(name)
            elif "collection" in msg and "exists" in msg:
                already_existed.append(name)
            else:
                raise

    print("Created collections:", created)
    print("Already existed:", already_existed)


def main():
    client = MongoClient(MONGO_URI)

    # Ping to verify connectivity
    client.admin.command("ping")
    print("✅ Connected to MongoDB")

    db = client[DB_NAME]
    print("✅ Using database:", db.name)

    create_collections(client, DB_NAME, DEFAULT_COLLECTIONS)


if __name__ == "__main__":
    main()

