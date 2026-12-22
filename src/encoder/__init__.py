"""The company-match pair encoder, served (its own image: Dockerfile.encoder).

A fine-tuned mDeBERTa reads two companies as text (src/consolidator/ml/
pair_text.py) and returns one logit; the consolidator asks it over HTTP for
the pairs its rule has already found. Model card: ml/README.md, "A language
model beside the trees" and "Served on the iGPU".
"""
