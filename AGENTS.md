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

## 4. Precision- & Trainings-Standard (Low-Precision-Doktrin)
- **Master-Weights & Stochastic Rounding**: Explizit per YAML konfigurierbar über `precision.master_dtype` (`fp32` oder `bf16`), `precision.stochastic_rounding` (`true`/`false`) und `precision.optimizer_state_dtype` (`fp32`/`bf16`), kombiniert mit **`bf16` Autocast**. Bestehende `fp32`-Baseline-/Colab-Configs bleiben unverändert rückwärtskompatibel; `bf16`-Master-Weights nutzen den dedizierten `BF16MasterAdamW` ohne stille Fallbacks (Phase 1: Elimination der `fp32`-Master-Weights via Stochastic Rounding; Phase 2: 8-Bit-Optimizer-States -> Ziel 6 Bytes/Parameter).
- **Lokaler PC (`RTX 3060 12 GB`, Ampere)**: Primäre Forschungs- und Benchmark-GPU für Low-Precision-Training-Experimente (~30M–50M Proxy-Modelle, A/B/C-Vergleiche) sowie Entwicklung und Tests.
- **Colab-Training** (optional für Skalierungsläufe): A100 / L4 / G4 / H100 / Blackwell mit automatischer Checkpoint-Sicherung (`save_total_limit = 2`) und `resume_from_checkpoint=True`.
- **Colab-Secrets**: In allen Colab-Notebooks/Setup-Zellen immer `GITHUB_TOKEN` (privates Repo) und `HF_TOKEN` (für schnelleres, authentifiziertes HuggingFace-Streaming) per `google.colab.userdata.get(...)` laden und als `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` in `os.environ` exportieren (niemals im Klartext ins Repo schreiben).

## 5. Git-Disziplin & Modell-Auswahl
- Nach jedem lauffähigen Meilenstein wird sauber committed, damit kaputte Experimente sofort zurückgerollt werden können.
- Für dieses Projekt wird ausschließlich ein Gemini-Modell in Antigravity verwendet.

## 6. Public-Repo Secret- & Privacy-Schutz (Zero-Leak-Regel)
- Dieses Repository ist **öffentlich (Public)** auf GitHub (`Leranias/LMM-Experiment`).
- **Niemals** Tokens (`GITHUB_TOKEN`, `HF_TOKEN`, API-Keys), Passwörter, Private Keys, echte E-Mail-Adressen oder persönliche lokale Systempfade in Code, Configs, Notebooks, Docs oder Log-/Summary-Dateien committen.
- Alle generierten Logs/Summaries, die ins Repo wandern, dürfen ausschließlich **repo-relative Pfade** enthalten; Git-Commits erfolgen ausschließlich unter der verifizierten GitHub-Noreply-Identität (`Leranias <151139865+Leranias@users.noreply.github.com>`).
- Ein lokaler `.git/hooks/pre-commit`-Guard prüft jeden Commit vorab automatisch und blockiert bei Verdacht hart (niemals per `--no-verify` umgehen!).
