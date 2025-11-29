# BIOSEALID

BIOSEALID is a prototype research project that explores hiding face embeddings inside images (a covert embedding container) using deep learning. The project includes a training/inference notebook, a design report, and dataset links used during development.

**Key files**
- `final-cv.ipynb`: Jupyter notebook containing model definition, training loop, evaluation and visualization.
- `BioSealID.pdf`: Project report and results (attached to the workspace).
- `liens_kaggle_dataset.txt`: Links used for dataset and Kaggle code references.
- Saved model outputs (created after training): `encoder.h5`, `decoder.h5`, `full_model.h5`.

**Project overview**
- Purpose: embed face-like embeddings into cover images, then recover embeddings from the modified "container" images using a decoder network. This can be used for steganographic embedding of biometric vectors for research purposes.
- Approach: encoder network injects an embedding into an image; a decoder network attempts to recover the embedding. Training optimizes a combination of image (cover) reconstruction loss and embedding recovery loss.

**Dataset / Links**
- Dataset used: https://www.kaggle.com/datasets/juice0lover/face-identification

See `liens_kaggle_dataset.txt` for direct links.

**Requirements**
- Python 3.8+ recommended.
- GPU recommended for training (TensorFlow + CUDA), but CPU will run the notebook for small experiments.
- Install dependencies from `requirements.txt` (provided).

Quick setup (PowerShell on Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If using Bash / macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Notebook: `final-cv.ipynb`**
- Open with Jupyter: `jupyter notebook final-cv.ipynb` or `jupyter lab`.
- Main sections:
  - Imports & device setup (TensorFlow GPU config)
  - Model definitions: `build_encoder()` and `build_decoder()`
  - Custom noise scheduler and Gaussian noise layer
  - Training loop using `full_model.fit(...)`
  - Evaluation and visualization (difference heatmap, cosine similarity)

**How to train (summary)**
1. Prepare a folder with face images matching the notebook's expected structure (one person per subfolder) or adapt the `load_images_from_folders()` helper in the notebook.
2. Generate/prepare embedding vectors (the notebook includes `generate_face_like_embedding()` to create synthetic embeddings for testing).
3. Run the training cell(s): the notebook runs `full_model.fit(...)` and saves `encoder.h5`, `decoder.h5`, and `full_model.h5`.

**Inference example (from notebook)**
- Use the saved `encoder` to create a container image from a cover and an embedding, then recover the embedding via `decoder`:

```python
# load models
from tensorflow.keras.models import load_model
encoder = load_model('encoder.h5', compile=False)
decoder = load_model('decoder.h5', compile=False)

# prepare `secret_vec` and `cover_img` as in notebook
container_pred = encoder.predict([secret_vec, cover_img])
recovered_emb = decoder.predict(container_pred)
```

**Tips & Notes**
- The notebook uses both `tensorflow` and `torch` (for generating synthetic embeddings). You can remove `torch` if you prefer pure NumPy-based embedding generation.
- Models and heavy training require substantial memory; reduce `IMG_H`, `IMG_W`, and `BATCH_SIZE` for smaller experiments.
- The project is experimental and intended for research. When working with biometric data, follow applicable laws and ethical guidelines.



