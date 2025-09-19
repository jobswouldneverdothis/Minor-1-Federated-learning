# Federated Learning Demo – Preprocessed User Data

This repo contains:
- `user_data/`: per-user CSVs (TF-IDF features + labels)
- `parse_mind.py`: preprocessing script to regenerate data from MIND-small

## How to use
Person 2 (ML engineer):
- Use `user_data/` as input for Flower clients
- Each CSV corresponds to one user’s local dataset

Person 3 (Presenter):
- Use `main.py` (to be added) to show federated training logs
