# AI Detector - Stylometric Baseline (Phase 1 Complete)

## Current Status
✅ **Model trained and evaluated** with FPR=0.2 locked in (p20 threshold)

### Model Performance
- **Threshold**: -0.4695565935324149
- **False Positive Rate**: 20% (flags 2,566 out of 12,830 genuine essays)
- **True Positive Rate**: 79.67% (catches 17,920 out of 22,492 AI essays)

### Datasets
- **Training**: 115,463 genuine student essays (IvyPanda 90% split)
- **Validation Genuine**: 12,830 holdout essays
- **Test LLM**: 22,492 AI-generated essays (Mistral, Llama, DeepSeek, ChatGPT)

### Files
- `train_ivypanda_hf.py` - Training script (trains model end-to-end)
- `fetch_llm_essays.py` - Dataset fetcher (downloads LLM essays)
- `evaluate_sensitivity.py` - Evaluation script (computes FPR/TPR/ROC)
- `ml_pipeline_prototype.py` - Feature extraction (11 stylometric features)
- `baseline_isolation_forest.py` - Alternative baseline (file-based training/eval)
- `requirements.txt` - Python dependencies
- `models/if_ivypanda.joblib` - Trained Isolation Forest model
- `models/if_ivypanda_holdout_report.json` - Holdout score statistics
- `models/sensitivity_report.json` - Full ROC/FPR/TPR table
- `MODEL_CONFIG.json` - Locked deployment config (this phase)

### Quick Start (Resume)
```bash
# Score new essays
python -c "
import joblib
from ml_pipeline_prototype import feature_vector_from_text, load_nlp

bundle = joblib.load('./models/if_ivypanda.joblib')
nlp = load_nlp()
threshold = -0.4695565935324149

text = 'Your essay here...'
doc = nlp(text)
score = bundle['isolation_forest'].score_samples(
    bundle['scaler'].transform(feature_vector_from_text(text, nlp).reshape(1, -1))
)[0]
print(f'Score: {score}')
print(f'Flagged: {\"YES\" if score < threshold else \"NO\"}')
"
```

### Next Phase
**Vector Database Validation** (pgvector deployment on PostgreSQL)
- Deploy Docker PostgreSQL + pgvector extension
- Design tenant isolation schema
- Ingest pre-computed Sentence-BERT embeddings
- Validate IVFFlat cosine similarity latency/accuracy

---
**Training Date**: 2026-04-08 | **Framework**: scikit-learn + spaCy
