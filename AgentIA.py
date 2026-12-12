import sys
import chromadb
import ollama


# Fonction pour obtenir l'embedding d'un texte en utilisant le modèle "nomic-embed-text"
def get_embedding(texte: str, is_query: bool = False) -> list[float]:
  prefixe = "search_query: " if is_query else "search_document: "
  response = ollama.embeddings(
      model="nomic-embed-text",
      prompt=f"{prefixe}{texte}",
  )
  return response["embedding"]


# Connexion a la base de donnees ChromaDB et recuperation de la collection "latex_inference_rules"
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("inference_rules")


print(
    "Agent IA expert sur des règles d'inférence en LaTeX.\n"
    "Collez votre question/schéma TikZ puis tapez 'FIN' sur une nouvelle ligne"
    " (ou Ctrl+D) pour lancer l'audit (tapez 'q' ou 'exit' pour quitter).\n"
)

# Mise en place de l'historique de la conversation
historique = []

while True:
  print("Vous > ", end="", flush=True)
  lignes = []
  while True:
    try:
      ligne = input()
    except EOFError:  # Permet aussi de valider avec Ctrl+D
      break

    mot_cle = ligne.strip()
    if not lignes and mot_cle.lower() in {"q", "quit", "exit"}:
      print("Au revoir !")
      sys.exit(0)
    if mot_cle == "FIN":
      break
    lignes.append(ligne)

  question = "\n".join(lignes).strip()
  if not question:
    continue

  # On vectorise la question posée par l'utilisateur et on récupère les chunks les plus proches dans la collection ChromaDB
  vecteur_q = get_embedding(question, is_query=True)
  resultats = collection.query(query_embeddings=[vecteur_q], n_results=9)

  # Extrait la liste des textes trouvés (renvoie [[]] par sécurité si la clé 'documents' est absente)
  docs = resultats.get("documents", [[]])[0]
  contexte = (
      "\n\n".join(docs) if docs else "Aucun chunk trouvé pour cette question."
  )

  # Prompt avancé pour l'audit complet
  prompt = rf"""Tu es un auditeur formel en cybersécurité. Vérifie si le modèle TikZ fourni est valide et conforme en t'appuyant STRICTEMENT sur les définitions et règles du contexte ci-dessous. Si une information est absente du contexte, indique-le clairement.

Ton audit répond séquentiellement à deux questions fondamentales :
1. Le schéma respecte-t-il le modèle structurel imposé ? (Sinon, proposer une correction).
2. Le schéma respecte-t-il les règles d'inférence en confidentialité ? (Sinon, proposer une correction).

Procède OBLIGATOIREMENT en 3 étapes dans l'ordre :

ÉTAPE 1 : Validation structurelle (Respect du modèle imposé)
1. Extraction littérale obligatoire (recopie mot pour mot chaque élément du code TikZ avant toute analyse) :
   - Nœuds de la chaîne : liste chaque nœud avec son identifiant et son 3ème paramètre exact (f_type) et 4ème paramètre exact (c_level).
   - Flèches : liste uniquement les arêtes \draw[->] présentes dans le code.
2. Vérification des 4 contraintes structurelles sur cette liste extraite :
   - Unicité de la source : compte combien de nœuds ont exactement le 3ème paramètre égal à "Creation" (il doit y en avoir STRICTEMENT 1).
   - Initialisation valide : vérifie que le 4ème paramètre (c_level) de ce nœud Creation est différent de \perp.
   - Accessibilité : vérifie que chaque nœud de la liste est atteignable depuis le nœud Creation en suivant les flèches \draw[->] extraites.
  - Monotonie des niveaux : pour tout nœud v recevant une flèche (u) -- (v) :
  * Si c_level(v) == \perp : la monotonie est AUTOMATIQUEMENT RESPECTÉE (héritage direct, aucune comparaison de rang à faire).
  * Sinon (c_level(v) != \perp) : affiche explicitement A = rang(c_level(v)) et B = rang(sortie de u), puis conclut : [VALIDE car A <= B | ANOMALIE DE MONOTONIE car A > B] (rappel : \emptyset=0 < C_1=1 < ... < Secret=999).

- Si au moins une contrainte échoue : déclare le modèle NON VALIDE, liste les anomalies et passe directement à l'ÉTAPE 3 (sans exécuter l'ÉTAPE 2).
- Sinon : déclare le modèle VALIDE et passe à l'ÉTAPE 2.

ÉTAPE 2 : Analyse de confidentialité (Règles d'inférence R init, R1, R2, R4)
Uniquement si l'ÉTAPE 1 est validée :
1. Initialisation (R init) : initialise \underline{{E_{{ef}}}} = \emptyset (rang = 0) pour chaque enclave du système.
2. Propagation nœud par nœud le long des flèches \draw[->] en appliquant les règles du contexte (\emptyset = 0, C_k = k, Secret = 999, et \perp = héritage du niveau reçu ; un nœud Creation applique R1 avec son c_level) :
   - [Nœud (Enclave)] -> [Règle] -> [Donnée sortie (rang)] -> [\underline{{E_{{ef}}}} de l'enclave (rang)]
3. Bilan de conformité (\underline{{E_{{ef}}}} \leq \underline{{e}}) : pour CHAQUE enclave, compare les deux entiers X et Y avant de conclure :
   - Enclave [nom] : \underline{{E_{{ef}}}} = [niveau] (X = [rang]) vs \underline{{e}} = [niveau] (Y = [rang]) -> [CONFORME car X <= Y | VIOLATION DE CONFIDENTIALITÉ car X > Y]

ÉTAPE 3 : Remédiation (Uniquement si le modèle est NON VALIDE ou présente une VIOLATION)
- Liste numérotée des corrections génériques à apporter pour chaque anomalie ou violation détectée.
- Bloc complet du code LaTeX/TikZ corrigé (\begin{{tikzpicture}} ... \end{{tikzpicture}}) prêt à l'emploi, avec un commentaire (%) sur chaque ligne modifiée.

CONTEXTE :
{contexte}

QUESTION :
{question}
"""

  # LLM generation de texte avec le prompt avancé
  response = ollama.generate(
      model="llama3.1",
      prompt=prompt,
      options={"temperature": 0.0, "num_ctx": 8192},
  )

  # response['response'] extrait le texte généré par le modèle depuis le dictionnaire renvoyé par la fonction ollama.generate()
  print(f"\nAgent IA > {response['response']}\n")