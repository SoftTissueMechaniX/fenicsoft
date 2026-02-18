# 🐳 Guide de Survie Docker : Images, Conteneurs & Montage

## 1. Gestion du Cycle de Vie

Docker ne peut pas supprimer une image si un conteneur (même arrêté) l'utilise. Voici l'ordre logique à suivre :

### 🛑 Arrêter et Supprimer

| Action | Commande | Note |
| --- | --- | --- |
| **Lister tout** | `docker ps -a` | Affiche les conteneurs actifs ET arrêtés. |
| **Stopper** | `docker stop <ID_ou_NOM>` | Envoie un signal d'arrêt propre. |
| **Forcer l'arrêt** | `docker kill <ID_ou_NOM>` | Coupe instantanément (plus brutal). |
| **Supprimer conteneur** | `docker rm <ID_ou_NOM>` | Libère l'image associée. |
| **Supprimer image** | `docker rmi <IMAGE_NAME>` | Supprime l'image du disque. |

### 🧹 Nettoyage Rapide (Le "Prune")

Pour éviter d'accumuler des conteneurs inutiles après tes tests :

* `docker container prune` : Supprime **tous** les conteneurs arrêtés.
* `docker image prune` : Supprime les images "dangling" (sans nom).
* `docker system prune -a` : **Nettoyage total** (conteneurs arrêtés et images non utilisées).

---

## 2. La Notion de "Binding" (Montage de Volume)

Par défaut, un conteneur est **éphémère** : si tu le supprimes, les fichiers créés à l'intérieur disparaissent. Le **Bind Mount** permet de lier un dossier de ton serveur (Host) à un dossier dans le conteneur.

### Pourquoi l'utiliser ?

1. **Persistance** : Tes résultats de calculs (outputs) restent sur ton disque dur.
2. **Développement** : Tu modifies ton code sur ton bureau, et le conteneur voit les changements instantanément.

### Analyse de ta commande :

```bash
docker run -ti --rm \
  --mount type=bind,src=$(pwd)/source,dst=/hydrogels/source \
  --mount type=bind,src=$(pwd)/outputs,dst=/hydrogels/outputs \
  dolfin:v2019.2.0.dev0

```

* `--rm` : Supprime automatiquement le conteneur dès que tu le quittes (très propre !).
* `src=$(pwd)/source` : Le dossier source sur ton serveur SSH.
* `dst=/hydrogels/source` : Où ce dossier apparaît à l'intérieur du Docker.

---

## 3. Aide-mémoire Construction (Build)

Pour créer tes propres images à partir des Dockerfiles fournis :

```bash
# Build standard
docker build -t dolfin_mech:latest -f docker/dolfin_mech/Dockerfile .

# Build version spécifique (ex: pour dolfin_mech)
docker build -t dolfin:v2019.2.0.dev0 -f docker/dolfin/Dockerfile .

# rosaly hydrogels: if you have git clone repo in Git, then:
docker build  -t rosaly_hydrogels:latest   -f ~/Documents/Git/hydrogels/docker/rosaly_hydrogels/Dockerfile   ~/Documents/Git/hydrogels

```



> **Astuce :** Si tu es à l'intérieur d'un conteneur en mode interactif (`-it`) et que tu veux en sortir sans le stopper, utilise la combinaison de touches `Ctrl + P` puis `Ctrl + Q`.
