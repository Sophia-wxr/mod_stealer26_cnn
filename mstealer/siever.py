#!/usr/bin/env python3

import sys
import os
import uuid
import time
import datetime
import jsonpickle
import xz
import numpy as np

sys.path.append("./mstealer")
from mstealer.config import GlobalConfig
cfg = GlobalConfig()
from mstealer.stats import Stats
stats = Stats()
sys.path.append("./backend/booster")
import booster

###
# Helper functions
###

def extract_a0_from_v0v1(v0,v1):
    '''
    Simple function to extract the a0 out of (v0,v1)
    '''
    if v0 < 0:
        sign = -1
    else:
        sign = 1
    # v1 is more precise since it is a square root (and not 3rd root).
    return sign * np.abs(v1)

###
# Siever
###

PEELOFF_HANDLER   = 0
HYPERPLAN_HANDLER = 1

class Siever(dict):

    def __init__(self, dnn_obj):
        self.dnn_obj = dnn_obj
        self.instance = dnn_obj.instance
        self.input_dimension = dnn_obj.get_input_dimension()
        self.with_gradient = False
        self.with_adaptive_gradient_descent = False
        self.ref_index = 0
        self.debug = False
        self.name = uuid.uuid4().hex.upper()[:8]
        self['linear_zones'] = []
        self['nl_zones'] = []
        self['stats'] = {
            'initial_run': None,
            'total_time': 0.0,
            'nr_iterations': 0
        }
        self.results_dir = './sieving_results'
        self.peeloff_handler = None
        self.hyperplan_handler = None
        if cfg.dbg_siever:
            self.enable_debug()

    def enable_debug(self):
        self.debug = True

    def disable_debug(self):
        self.debug = False

    def enable_gradient(self):
        self.with_gradient = True

    def disable_gradient(self):
        self.with_gradient = False

    def get_ref_index(self):
        return self.ref_index

    def set_ref_index(self, ref_index):
        self.ref_index = ref_index

    def get_name(self):
        return self.name

    def get_linear_zones(self):
        return self['linear_zones']

    def get_nl_zones(self):
        return self['nl_zones']

    def get_nr_nlzones(self):
        return len(self['nl_zones'])

    def get_nr_linear_zones(self):
        return len(self['linear_zones'])

    def display(self, summary=False):
        '''
        Displays the results stored within the instance.
        '''
        if summary:
            print(f"[+] SievingDB {self.name}: {self.get_nr_nlzones()} NL zones, {self.get_nr_linear_zones()} linear zones")
        else:
            print(f"[+] SievingDB {self.name}:")
            print(f"\t-> initial run: {self['stats']['initial_run']}")
            print(f"\t-> nr NL Zones: {self.get_nr_nlzones()}")
            print(f"\t-> nr linear Zones: {self.get_nr_linear_zones()}")
            print(f"\t-> nr iterations: {self['stats']['nr_iterations']}")
            print(f"\t-> total time spent: {self['stats']['total_time']:.2f}s")

    def print_dbg(self, dbg_tag, *args):
        if self.debug:
            print(f"[debug] {dbg_tag}: " + " ".join(map(str,args)))

    def has_handler(self, t):
        if t == HYPERPLAN_HANDLER:
            return self.hyperplan_handler is not None
        elif t == PEELOFF_HANDLER:
            return self.peeloff_handler is not None
        else:
            return False

    def add_peeloff_handler(self, new_handler, additional_params):
        self.peeloff_handler = [new_handler, additional_params]

    def add_hyperplan_handler(self, new_handler, additional_params):
        self.hyperplan_handler = [new_handler, additional_params]

    def call_peeloff_handler(self, Xi):
        handler, params = self.peeloff_handler
        return handler(Xi, params)

    def call_hyperplan_handler(self, hyperplan_signature):
        handler, params = self.hyperplan_handler
        return handler(hyperplan_signature, params)

    def import_db(self, fname):
        '''
        Creates a sieving object using serialization.
        '''
        if not fname:
            return None
        # Very important, we need to check consistencies.
        old_dnn = self.dnn_obj
        new_siever = None
        try:
            f = open(fname, 'rb')
            content = f.read()
            f.close()
            pikled_obj = xz.decompress(content)
            new_siever = jsonpickle.decode(pikled_obj)
        except Exception as e:
            print(f"[!] Importing from {fname} failed: {e}")
            return None

        # If this happens this can only be due to the user messing something
        # up so we need to warn them using an exception.
        new_dnn = new_siever.dnn_obj
        if old_dnn.instance == new_dnn.instance and old_dnn.is_HP == new_dnn.is_HP:
        # ~ if new_dnn == old_dnn:###### TODO: bugfix.
            new_siever.dnn_obj = old_dnn
            return new_siever
        raise RuntimeError("[!] This DB is not meant to be used for the current DNN selection! Try adjusting the instance or the AFs.")

    def export_db(self, fname=None):
        '''
        Exports the current object using serialization (later using full json).
        '''
        json_string = jsonpickle.encode(self)
        json_string_compressed = xz.compress(bytes(json_string,'ascii'))
        if not fname:
            fname = os.path.join(self.results_dir, f"db-net{self.dnn_obj.instance}-seed{self.dnn_obj.seed}-{self.name}.json.xz")

        try:
            f = open(fname, 'wb')
            f.write(json_string_compressed)
            f.close()
            return fname
        except Exception as e:
            print(f"[!] Exporting into {fname} failed: {e}")
            return None

    def __run_slow(self, nr_attempts, boundary, epsilon, alpha0=1e-2, dbg_tag='siever.run'):
        """
        Retrieves a list of `NL zones` using the so-called quotient oracle.
        Also retrieves a list of points belonging to a (locally)-linear-zone.

        The gradient descent is not mandatory although for some reason it does
        speed up the global computation perhaps by increasing the quality of
        the sieving.

        Important parameters:
        - boundary: depends on the model, could be determined automatically.
        - input_dimension: depends on the current layer being targeted.
        - nr_attempts: 256 is fine with HP models.

        Best empirical values for boundary:
        -----------------------------------
        instance {8/9/10/11}: 128
        instance {12,13}: 4096

        If nothing is specified we choose a small number as it will be
        increased regardless.
        """

        if not self['stats']['initial_run']:
            self['stats']['initial_run'] = datetime.datetime.today()

        nr_matches = 0
        nr_div_by_0 = 0
        nr_false_positive = 0
        nr_sqrt_neg = 0
        nr_flat = 0
        nr_peeloff_handler_fails=0
        nr_zero_lead_coef = 0

        nl_zones = []
        linear_zones = []
        inverse_function = None
        ei_subset_function = None
        norms = []
        stats.siever.nr_calls += 1

        ref_index = self.get_ref_index() # ref_index: the index used for normalization
        ei_indexes = list(range(self.input_dimension))
        ei_indexes.remove(ref_index)
        Ei = [ self.dnn_obj.create_point(list(epsilon*self.dnn_obj.get_Ei(i, self.input_dimension))) for i in range(self.input_dimension) ]

        t1 = time.time()
        for ii in range(nr_attempts):

            Xi = self.dnn_obj.get_random_point(self.input_dimension, B=boundary)
            norms.append(np.linalg.norm(Xi))

            if self.has_handler(PEELOFF_HANDLER):
                tl1 = time.time()
                ret, Xi, inverse_function, ei_subset_function = self.call_peeloff_handler(Xi)
                tl2 = time.time()
                self.print_dbg(dbg_tag, f"call_peeloff_handler() => {ret} took %.2fs" % (tl2-tl1))  # TODO.
                if ret:
                    nr_peeloff_handler_fails +=1
                    continue
                ei_indexes = ei_subset_function()

            if self.with_gradient:
                if self.with_adaptive_gradient_descent:
                    Xi, dfdx = self.dnn_obj.adaptive_gradient_descent(Xi, verbose=self.debug)
                else:
                    Xi, dfdx = self.dnn_obj.gradient_descent(Xi, nr_iterations=5, verbose=self.debug)

                if dfdx == 0:
                    self.print_dbg(dbg_tag, "likely constant") # TODO.
                    nr_flat += 1
                    continue

            self.print_dbg(dbg_tag, f"focusing on these dimensions: {[ref_index]} and {ei_indexes}")

            # Retrieve the normalizing coefficient, by default the first.
            df1_x0, df2_x0, df3_x0 = self.dnn_obj.compute_differentials_order_123(Xi, Ei[ref_index], inverse_function=inverse_function)
            # Then retrieve the first normalized one.
            df1_x1, df2_x1, df3_x1 = self.dnn_obj.compute_differentials_order_123(Xi, Ei[ei_indexes[0]], inverse_function=inverse_function)

            if df3_x0 == 0 or df2_x0 == 0:
                nr_div_by_0 += 1
                linear_zones.append(Xi)
                self.print_dbg(dbg_tag, "found a point in the linear area (1/2)")
                continue

            if (df2_x1/df2_x0) < 0:
                nr_sqrt_neg += 1
                self.print_dbg(dbg_tag, "dropping: square root of negative number.")
                continue

            v0b = self.dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = self.dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                nr_div_by_0 += 1
                linear_zones.append(Xi)
                self.print_dbg(dbg_tag, "found a point in the linear area (2/2)")
                continue

            delta = np.abs(np.abs(v0b)-np.abs(v1b))
            if not delta < alpha0:
                nr_false_positive += 1
                self.print_dbg(dbg_tag, f"dropping: false positive ({float(v0b):.5f} vs {float(v1b):.5f})")
                continue

            self.print_dbg(dbg_tag, "got a match!")

            a1 = extract_a0_from_v0v1(v0b,v1b)
            hyperplan_signature = [ 0 for i in range(self.input_dimension) ]
            hyperplan_signature[ref_index] = 1
            hyperplan_signature[ei_indexes[0]] = a1
            self.print_dbg(dbg_tag, f"-- a{ref_index}: {1.0}")
            self.print_dbg(dbg_tag, f"-- a{ei_indexes[0]}: {float(a1):12f}: ({float(v0b):.12f}, {float(v1b):.12f}) -- {float(df1_x0):.8f} {float(df1_x1):.8f}")

            for i in range(len(ei_indexes)-1):
                df1_xi, df2_xi, df3_xi = self.dnn_obj.compute_differentials_order_123(Xi, Ei[ei_indexes[1+i]], inverse_function=inverse_function)
                v0b = self.dnn_obj.cbrt(df3_xi/df3_x0)
                v1b = self.dnn_obj.sqrt(df2_xi/df2_x0)
                ai = extract_a0_from_v0v1(v0b,v1b)
                hyperplan_signature[ei_indexes[1+i]] = ai
                self.print_dbg(dbg_tag, f"-- a{ei_indexes[1+i]}: {float(ai):.12f}: ({float(v0b):.12f}, {float(v1b):.12f}) -- {float(df1_x0):.8f} {float(df1_xi):.8f}")

            # A division by 0 is not something we want.
            if hyperplan_signature[0] == 0.0:
                nr_zero_lead_coef += 1
                continue

            # Let's normalize again so that we have a typical [1,a1,...] signature.
            tmp_hyperplan_signature = [ hyperplan_signature[i]/hyperplan_signature[0] for i in range(len(hyperplan_signature)) ]
            hyperplan_signature = tmp_hyperplan_signature

            # Post treatment handler
            if self.has_handler(HYPERPLAN_HANDLER):
                hyperplan_signature = self.call_hyperplan_handler(hyperplan_signature)

            nr_matches += 1
            nl_zones.append((Xi, hyperplan_signature))

        t2 = time.time()
        time_spent = t2-t1
        self.print_dbg(dbg_tag, f"{len(nl_zones)} candidates found, {nr_div_by_0+nr_flat} linear zones detected and {nr_false_positive+nr_sqrt_neg} non exploitable occurences out of {nr_attempts} attempts in {time_spent:.2f}s")
        average_norm = np.mean(norms)
        self.print_dbg(dbg_tag, f"Xi norm on average: {average_norm}")

        # Save the results
        self['nl_zones'] += nl_zones
        self['linear_zones'] += linear_zones
        self['stats']['total_time'] += time_spent
        self['stats']['nr_iterations'] += nr_attempts

        # Saving the statistics.
        stats.siever.nr_iterations += nr_attempts
        stats.siever.time_spent += time_spent
        stats.siever.nr_linear_zones += (nr_div_by_0+nr_flat)
        stats.siever.nr_nonlinear_zones += nr_matches
        stats.siever.nr_overlapping_zones += (nr_false_positive+nr_sqrt_neg)
        stats.siever.nr_peeloff_handler_fails += nr_peeloff_handler_fails
        stats.siever.nr_zero_lead_coef += nr_zero_lead_coef

        return nl_zones, linear_zones

    def __run_fast(self, nr_attempts, boundary, epsilon, alpha0=1e-2, truncation=0, dbg_tag='siever.run'):

        input_dimension = self.input_dimension
        current_seed = self.dnn_obj.get_seed()
        nl_zones = []
        linear_zones = []
        t1 = time.time()
        ref_index = self.get_ref_index() # ref_index: the index used for normalization
        data, nr_records = booster.FastSiever(self.dnn_obj.c_dnn, nr_attempts, boundary, epsilon, alpha0, seed=current_seed, ref_index=ref_index, truncation=truncation, verbose=self.debug)
        t2 = time.time()
        time_spent = t2-t1

        def regroup(seq, n):
            return [seq[i*(input_dimension*2):(i+1)*(input_dimension*2)] for i in range(n)]

        raw_candidates = regroup(data, nr_records)
        for raw_candidate in raw_candidates:
            c = (list(raw_candidate[:input_dimension]), list(raw_candidate[input_dimension:]))
            nl_zones.append(c)

        self.print_dbg(dbg_tag, f"{len(nl_zones)} candidates found out of {nr_attempts} attempts in {time_spent:.2f}s")
        # Save the results
        self['nl_zones'] += nl_zones
        self['linear_zones'] += linear_zones
        self['stats']['total_time'] += time_spent
        self['stats']['nr_iterations'] += nr_attempts

        return nl_zones, linear_zones

    def run(self, nr_attempts, boundary, epsilon, alpha0=1e-2, turbo=False, truncation=8, dbg_tag='siever.run'):
        if turbo and self.dnn_obj.c_dnn:
            return self.__run_fast(nr_attempts, boundary, epsilon, alpha0=alpha0, truncation=truncation, dbg_tag=dbg_tag)
        else:
            return self.__run_slow(nr_attempts, boundary, epsilon, alpha0=alpha0, dbg_tag=dbg_tag)
