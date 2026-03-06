#!/usr/bin/env python3

from mstealer.config import GlobalConfig
cfg = GlobalConfig()
from mstealer.display import stats_print

class SieverStats:

    def __init__(self):
        self.nr_iterations = 0
        self.total_time = 0.0
        self.nr_iterations = 0
        # Each run updates these counters
        self.nr_nonlinear_zones = 0         # Number of hyperplan detected
        self.nr_overlapping_zones = 0       # Number of overlapping NL zones
        self.nr_linear_zones = 0            # Number of linear zones
        self.nr_peeloff_handler_fails = 0   # With layer 1 and above, the peeling-off may fail.
        self.nr_zero_lead_coef = 0
        self.nr_iterations = 0
        self.nr_calls = 0
        self.time_spent = 0.0

    def display(self, single=False):

        if not cfg.with_stats:
            return

        if single:
            stats_print("--------------- [ STATS ] ---------------")
        L = [self.nr_nonlinear_zones,self.nr_overlapping_zones,self.nr_linear_zones]
        L += [self.nr_zero_lead_coef,self.nr_peeloff_handler_fails]
        total_nr_zones = sum(L)
        if total_nr_zones and self.nr_calls:
            stats_print(f"stats.siever.nr_nonlinear_zones: {self.nr_nonlinear_zones} ({self.nr_nonlinear_zones/total_nr_zones*100:.2f}%)")
            stats_print(f"stats.siever.nr_linear_zones: {self.nr_linear_zones} ({self.nr_linear_zones/total_nr_zones*100:.2f}%)")
            stats_print(f"stats.siever.nr_overlapping_zones: {self.nr_overlapping_zones} ({self.nr_overlapping_zones/total_nr_zones*100:.2f}%)")
            stats_print(f"stats.siever.nr_peeloff_handler_failures: {self.nr_peeloff_handler_fails} ({self.nr_peeloff_handler_fails/total_nr_zones*100:.2f}%)")
            stats_print(f"stats.siever.nr_zero_lead_coefficients: {self.nr_zero_lead_coef} ({self.nr_zero_lead_coef/total_nr_zones*100:.2f}%)")
            stats_print(f"stats.siever.nr_calls_to_run: {self.nr_calls} ({self.time_spent/self.nr_calls:.2f} secs per call)")
            stats_print(f"stats.siever.time: {self.time_spent:.2f} secs")
        if single:
            stats_print("-----------------------------------------")

class Layer0Stats:

    def __init__(self):
        self.nr_iterations = 0
        self.total_time = 0.0
        self.nr_iterations = 0

        # Durations recorded
        self.time_siever = 0.0
        self.time_db_update = 0.0
        self.time_sig_fixup = 0.0
        self.time_hyperplan_detection = 0.0
        self.time_cheating_display = 0.0

    def display(self, single=False):

        if not cfg.with_stats:
            return

        total_time  = self.time_siever + self.time_db_update
        total_time += self.time_sig_fixup + self.time_hyperplan_detection
        total_time += self.time_cheating_display

        if single:
            stats_print("--------------- [ STATS ] ---------------")
            # ~ stats_print(f"stats.layer0.network.nr_neurons: {self.time_siever}")
            # ~ stats_print(f"stats.layer0.network.nr_params: {self.time_siever}")
        if total_time:
            stats_print(f"stats.layer0.timing.sieving_process: {self.time_siever:.2f} secs ({self.time_siever/total_time*100:.2f}%)")
            stats_print(f"stats.layer0.timing.dbupdate: {self.time_db_update:.2f} secs ({self.time_db_update/total_time*100:.2f}%)")
            stats_print(f"stats.layer0.timing.signature_fixup_ALZ: {self.time_sig_fixup:.2f} secs ({self.time_sig_fixup/total_time*100:.2f}%)")
            stats_print(f"stats.layer0.timing.hyperplan_detection: {self.time_hyperplan_detection:.2f} secs ({self.time_hyperplan_detection/total_time*100:.2f}%)")
            stats_print(f"stats.layer0.timing.cheating_display: {self.time_cheating_display:.2f} secs ({self.time_cheating_display/total_time*100:.2f}%)")
        stats_print(f"stats.layer0.timing.total: {total_time:.2f} secs")
        if single:
            stats_print("-----------------------------------------")

class LayerNStats:
    pass

class Stats:
    '''
    Singleton class used for grabbing statistics.
    This allows to simplify the arguments of functions.

    Adapted from https://www.index.dev/blog/how-to-set-global-variables-python
    '''
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.data_complexity = 0
            cls._instance.siever = SieverStats() # Siever
            cls._instance.layer0 = Layer0Stats() # Layer0
            cls._instance.layerN = LayerNStats() # LayerN

        return cls._instance

    def display(self):

        if not cfg.with_stats:
            return

        stats_print("--------------- [ STATS ] ---------------")
        stats_print(f"stats.global.nr_calls_F: {self.data_complexity}")
        # ~ stats_print(f"\tTime spent: {self.time_spent:.2f}s")
        self.siever.display()
        self.layer0.display()
        stats_print("-----------------------------------------")
