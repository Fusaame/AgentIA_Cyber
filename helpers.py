import chromadb



def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")

    for col in client.list_collections():
        print(col.name)


def delete_collection(name: str, db_path: str = "./chroma_db") -> None:
  client = chromadb.PersistentClient(path=db_path)
  try:
    client.delete_collection(name=name)
    print(f"Collection '{name}' supprimée.")
  except Exception as e:
    print(f"Aucune collection '{name}' à supprimer ({e}).")



get_collection()
collections_a_supprimer = [
   
]

#for col in collections_a_supprimer:
#  delete_collection(col)