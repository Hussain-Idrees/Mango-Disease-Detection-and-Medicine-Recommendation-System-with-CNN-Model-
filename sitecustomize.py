"""Compatibility shims for loading legacy Keras models in Keras 3.

The project ships models that were serialized with an older Keras module layout.
This module is imported automatically by Python at startup and restores the
legacy import path plus a couple of config differences that Keras 3 rejects.
"""

from __future__ import annotations

import os
import sys
import types
from importlib import import_module


os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
# Reduce verbose TensorFlow startup logs and noisy deprecation warnings globally.
# These run early via sitecustomize so imports are quieter for the whole process.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import warnings
# Hide third-party deprecation/future warnings that are noisy for end-user runs.
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _patch_from_config(layer_cls, transform):
    original_from_config = layer_cls.from_config

    def _compat_from_config(cls, config):
        return original_from_config(transform(dict(config)))

    layer_cls.from_config = classmethod(_compat_from_config)


# NOTE: A previous version of this file installed empty stub modules for
# `keras.src.engine.functional` to support loading a model that was serialized
# with a mismatched Keras version. With TensorFlow 2.13.0 / Keras 2.13.1 (the
# pinned, matching versions), the real `keras.src` package provides those
# modules natively — installing stubs here would *shadow* the real package and
# break every `keras.src.*` import. So no Keras stubbing is done anymore.