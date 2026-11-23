"""Learned matching: the company-match model, its features and its runtime.

Training lives outside the image (ml/ at the repo root); everything the
serving path needs is here, and the training code imports it from here, so
there is one implementation of every feature.
"""
