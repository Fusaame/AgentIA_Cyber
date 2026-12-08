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
collection = client.get_collection("latex_inference_rules_final")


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
  prompt = rf"""Tu es un auditeur formel en cybersécurité. Réponds à la question posée en t'appuyant STRICTEMENT sur le contexte fourni ci-dessous. Si une information n'est pas présente dans le texte, indique-le clairement.

Ton audit répond à deux questions fondamentales et séquentielles :
1. Le schéma respecte-t-il le modèle imposé ? (Si non, proposer une solution).
2. Le schéma respecte-t-il les règles d'inférence ? (Si non, proposer une solution).

Échelle mathématique universelle des niveaux de confidentialité (pour toute comparaison d'ordre) :
- Associe un rang numérique à chaque niveau : \emptyset = 0, C_k = k (ex: C_1 = 1, C_2 = 2...), Secret = \infty.
- Le symbole \perp désigne l'héritage du niveau de la donnée reçue en entrée.

Procède OBLIGATOIREMENT en suivant ces étapes dans l'ordre :

ÉTAPE 1 : Validation structurelle (Respect du modèle imposé)
Extrais littéralement les éléments du code TikZ et vérifie les axiomes structurels du contexte :
1. Unicité de la source : chaque chaîne fonctionnelle (sfc) doit posséder STRICTEMENT un seul nœud de type Creation.
2. Initialisation valide : le nœud Creation ne peut pas avoir c_level = \perp.
3. Accessibilité : tous les nœuds de la chaîne doivent être accessibles depuis le nœud Creation par un chemin orienté de flèches \draw[->] (aucun nœud isolé).
4. Monotonie des niveaux : pour tout nœud hors Creation, son c_level de sortie doit être égal à \perp ou de rang inférieur ou égal au niveau de la donnée reçue (aucune élévation de confidentialité).

- Si au moins une anomalie structurelle est détectée : déclare le modèle NON VALIDE, liste chaque anomalie sans passer à l'ÉTAPE 2, et passe directement à l'ÉTAPE 3.
- Sinon : déclare le modèle VALIDE et passe à l'ÉTAPE 2.

ÉTAPE 2 : Analyse de confidentialité (Respect des règles d'inférence R init à R4)
Uniquement si l'ÉTAPE 1 est validée :
1. Initialisation (R init) : initialise \underline{{E_{{ef}}}} = \emptyset (rang 0) pour chaque enclave du système.
2. Propagation le long des flèches \draw[->] :
   - Le nœud Creation produit une donnée de niveau égal à son c_level et met à jour \underline{{E_{{ef}}}} de son enclave à ce niveau.
   - À chaque flèche (u) -- (v), le nœud v reçoit en entrée (\underline{{v}}) le niveau de sortie du nœud u.
   - Si v est de type Transit avec Action=ciphered et Crypt=True (R3) : \underline{{E_{{ef}}}} de son enclave n'augmente pas, et la donnée chiffrée transite vers le nœud suivant.
   - Pour tout autre nœud (Read, Write, Storage, ou Transit avec Action!=ciphered via R1/R2/R4) : le besoin effectif de son enclave devient \underline{{E_{{ef}}}} = \underline{{E_{{ef}}}} \oplus \underline{{v}} (le maximum entre son besoin actuel et le niveau reçu \underline{{v}}). La donnée en sortie de v vaut \underline{{v}} si c_level = \perp, ou c_level sinon.
3. Critère de conformité (\underline{{E_{{ef}}}} \leq \underline{{e}}) : pour chaque enclave, compare le rang de son besoin effectif final \underline{{E_{{ef}}}} avec le rang de son niveau de protection intrinsèque \underline{{e}} :
   - Si rang(\underline{{E_{{ef}}}}) > rang(\underline{{e}}) : déclare explicitement une VIOLATION DE CONFIDENTIALITÉ sur cette enclave.
   - Si rang(\underline{{E_{{ef}}}}) <= rang(\underline{{e}}) : déclare l'enclave CONFORME.

ÉTAPE 3 : Remédiation (Uniquement si le modèle est NON VALIDE ou présente une VIOLATION)
- Liste numérotée des corrections génériques à apporter pour résoudre chaque anomalie structurelle ou violation de confidentialité détectée.
- Fournis obligatoirement le bloc complet du code LaTeX/TikZ corrigé (\begin{{tikzpicture}} ... \end{{tikzpicture}}) prêt à l'emploi, en commentant (%) chaque ligne modifiée.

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