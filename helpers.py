import chromadb



def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")

    for col in client.list_collections():
        print(col.name)


get_collection()