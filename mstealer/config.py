#!/usr/bin/env python3

class GlobalConfig:
    '''
    Singleton class used for sharing the configuration accross the modules.
    This allows to simplify the arguments of functions.

    Adapted from https://www.index.dev/blog/how-to-set-global-variables-python
    '''
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            # Enable or not a clean abort (mostly for big networks)
            cls._instance.early_abort = False
            # Display
            cls._instance.with_color = False
            cls._instance.with_cheat = False
            cls._instance.with_stats = False
            cls._instance.limit = 5
            # Debugging
            cls._instance.dbg_gradient = False
            cls._instance.dbg_siever = False
            cls._instance.dbg_nlzones = False
            cls._instance.dbg_lzones = False
            cls._instance.dbg_bij = False
            cls._instance.dbg_a0 = False
            cls._instance.dbg_layer0 = False
            cls._instance.dbg_layer1 = False
            cls._instance.dbg_layerN = False
        return cls._instance
