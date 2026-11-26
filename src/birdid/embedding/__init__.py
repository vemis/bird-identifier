"""Audio -> window embeddings. The only layer that imports TensorFlow/Perch.

Keep this file free of TensorFlow imports: birdid.embedding.gpu must run before
TensorFlow is imported, and importing a submodule runs this file first.
"""
