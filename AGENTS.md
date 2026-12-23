# Projektregeln – Qwen 1-Bit + Mamba-Kontext + Engram-Tabelle

Diese Regeln sind **NICHT VERHANDELBAR** und gelten verbindlich für jede Session in diesem Repository.

## 1. Keine stillen Config-Änderungen
- Hyperparameter, Precision-Einstellungen (`fp32` Master-Weights, `bf16`/`fp16` Autocast, `1.58bit`/`1bit`), Learning Rates, Backends (`pytorch_ssm` vs. `mamba_ssm`), Optimizer (`adamw` vs. `adamw8bit`) oder Modell-Architekturen dürfen **niemals** ohne ausdrückliche vorherige Genehmigung des Nutzers geändert werden.
- Wenn ein Lauf fehlschlägt (z. B. OOM, `NaN`/`Inf`-Loss, fehlendes Backend/Paket), wird der Fehler analysiert und gemeldet – **niemals** durch stilles Ändern der Config oder stilles Fallback „weggepfuscht“.

## 2. Immer zuerst planen
- Vor größeren Code- oder Architekturänderungen wird zuerst ein kurzer, klarer Plan vorgelegt (`/plan`) und auf ausdrückliche Freigabe gewartet.

## 3. Festplatten-Schutz (Anti-Datenmüll)
- `save_total_limit = 2` (maximal 2 Checkpoints gleichzeitig auf Platte) ist für **alle** Trainings-Skripte Pflicht und wird im Code hart validiert.
- Keine unbegrenzten lokalen Caches oder Zwischen-Checkpoints.
- Trainings-Datasets werden gestreamt (`streaming=True` in HuggingFace `datasets`), statt hunderte Gigabyte lokal herunterzuladen.

## 4. Precision- & Trainings-Standard
- Master-Weights (insbesondere in `BitLinear`-Layern) bleiben während des Trainings in **`fp32`**, kombiniert mit **`bf16` Autocast** (Mixed Precision) für Forward/Backward, damit kleine STE-Updates nicht weggerundet werden.
- Lokaler PC (`RTX 3060 12 GB`): ausschließlich für kleine Smoke-Tests (~10M Dummy-Modell) und Entwicklung.
- Colab-Training: A100 / G4 / H100 mit automatischer Checkpoint-Sicherung (`save_total_limit = 2`) und `resume_from_checkpoint=True`.
- Colab-Secrets: In allen zukünftigen Colab-Notebooks/Setup-Zellen immer `GITHUB_TOKEN` (privates Repo) und `HF_TOKEN` (für schnelleres, authentifiziertes HuggingFace-Streaming) per `google.colab.userdata.get(...)` laden und als `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` in `os.environ` exportieren (niemals im Klartext ins Repo schreiben).

## 5. Git-Disziplin & Modell-Auswahl
- Nach jedem lauffähigen Meilenstein wird sauber committed, damit kaputte Experimente sofort zurückgerollt werden können.
- Für dieses Projekt wird ausschließlich ein Gemini-Modell in Antigravity verwendet.
