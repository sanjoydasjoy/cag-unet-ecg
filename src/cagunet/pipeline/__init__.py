"""Connected runtime graph across Stage 2 -> Stage 7.

Import submodules directly (``cagunet.pipeline.runtime_graph``, ``.tensor_contracts``, ``.runtime_settings``,
...). This package does not re-export them: eager re-exports made every import of a light module (for example
``tensor_contracts``) load the whole runtime, which created import cycles with the encoder and uncertainty packages.
"""
