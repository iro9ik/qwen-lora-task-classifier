# Devoir Projet 6 : Fine-tuning LoRA pour Classification de Taches

Ce projet adapte le modele `Qwen/Qwen2.5-1.5B-Instruct` a une tache de classification de taches en JSON (`categorie`, `priorite`, `bloquant`) par fine-tuning SFT avec LoRA (`peft` et `trl`).

---

## Contenu du Dossier

- **classify_lora.py** : Script complet executant l'etape 1 (evaluation de base) et l'etape 2 (entrainement LoRA, rechargement, evaluation, fusion `merge_and_unload()` et verification).
- **fine_tune_test.ipynb** : Notebook complete et execute de bout en bout avec les sorties sauvegardees.
- **finetune_classification.ipynb** : Notebook de reference complet du pipeline.
- **fine_tuning_v1.ipynb** : Version courte du notebook d'entrainement et de fusion.
- **train.jsonl** : Jeu d'entrainement (`24` exemples au format ChatML).
- **val.jsonl** : Jeu de validation (`7` exemples au format ChatML).
- **eval_results.json** : Metriques et predictions detaillees avant et apres fine-tuning.
- **.gitignore** : Ignore les poids volumineux generes localement (`adaptateur/`, `modele_fusionne/`, `checkpoints/`, `*.safetensors`).

### Arborescence du Projet

```text
devoir projet 6/
├── classify_lora.py
├── fine_tune_test.ipynb
├── finetune_classification.ipynb
├── fine_tuning_v1.ipynb
├── train.jsonl
├── val.jsonl
├── eval_results.json
├── .gitignore
├── README.md
├── adaptateur/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── chat_template.jinja
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── checkpoints/
└── modele_fusionne/
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors
    └── tokenizer.json
```

---

## Description des Etapes

### Etape 1 : Evaluation du Modele de Base
- Chargement de `Qwen/Qwen2.5-1.5B-Instruct` en `bfloat16` sur GPU (ou `float32` sur CPU).
- Evaluation sur `val.jsonl` selon la validite JSON, la precision par champ (`categorie`, `priorite`, `bloquant`) et la correspondance exacte.

### Etape 2 : Fine-tuning SFT avec LoRA et Fusion
- Entrainement d'un adaptateur LoRA (`r=16`, `lora_alpha=32`, `8` epoques) sur `train.jsonl` avec `SFTTrainer`.
- Sauvegarde de l'adaptateur dans `adaptateur/`, rechargement depuis le disque avec `PeftModel.from_pretrained`, puis re-evaluation sur `val.jsonl`.
- Fusion de l'adaptateur avec le modele de base (`merge_and_unload()`), sauvegarde dans `modele_fusionne/` et verification sur le modele autonome recharge.

---

## Resultats Observes (`val.jsonl`, 7 exemples)

| Metrique | Modele de base | Fine-tune (LoRA) | Modele fusionne |
|---|---:|---:|---:|
| JSON valide | 100.0% | 100.0% | 100.0% |
| `categorie` correcte | 57.1% | 100.0% | 100.0% |
| `priorite` correcte | 28.6% | 100.0% | 100.0% |
| `bloquant` correct | 85.7% | 85.7% | 85.7% |
| Correspondance exacte | 14.3% | 85.7% | 85.7% |

Ces mesures portent sur un jeu de validation de `7` exemples et demontrent le comportement sur ce jeu reduit sans constituer un benchmark a grande echelle.

---

## Comment Executer

1. Installer les dependances (ou utiliser le conteneur GPU `projet-finetune`) :
   ```bash
   pip install torch transformers peft trl datasets accelerate
   ```
2. Lancer le pipeline complet :
   ```bash
   python classify_lora.py
   ```
3. Consulter les sorties executees dans `fine_tune_test.ipynb` et les metriques dans `eval_results.json`.
