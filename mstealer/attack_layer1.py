#!/usr/bin/env python3

import sys
import os
import time
# To shutdown some error messages
# - Does not work in Arch Linux and ProtoBuf still complains.
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np

# Internal API.
sys.path.append(".")
from mstealer.libDNN import convert_to_float64, get_func_composite, get_linear_function
sys.path.append("./mstealer/backend/booster")
from mstealer.nlzone import NonLinearZones, NonLinearZone
from mstealer.nlzone import NLZONE_SIG_HOLDER, NLZONE_CURRENT_LAYER_SIG_HOLDER
from mstealer.siever import Siever

# Configuration & display
from display import cheat_layer1_signature_recovery, apply_color, BRIGHT
sys.path.append("./mstealer")
from mstealer.config import GlobalConfig
cfg = GlobalConfig()

###
# Tools
###

def create_filter_Xi(current_layer):
    '''
    This function creates a filter that will be used with the solver.
    '''

    def filter_Xi(Xi, additional_params=None):

        if not additional_params or len(additional_params) != 3:
            # No invert_function means probably a bug, let's transform
            # this into an exception raise when the program is more stable.
            return 0, Xi, None, None

        dnn_obj, invert_function, boundary = additional_params
        input_dimension = len(Xi)

        def rescale_function(x):
            # Deprecated.
            return x

        for attempt in range(256):
            Xi_preimage = invert_function(Xi)
            L = []
            for li in range(current_layer):
                nr_neurons_at_li = len(dnn_obj.get_neurons(li))
                for neuron_id in range(nr_neurons_at_li):
                    answer, _ = dnn_obj.is_neuron_active_at_Xi(li, neuron_id, Xi_preimage) # TODO.
                    L.append(int(answer))

            # To be able to use the matrix inversion we need to be sure
            # that for this point Xi, L0^-1(Xi) does activate all the neurons.
            if sum(L) >= len(L)/2:
                # ~ print(f"Found it afer {attempt} attempts")
                return 0, Xi, invert_function, rescale_function

            # If it fails we need to generate a new Xi
            X1 = dnn_obj.get_random_point(input_dimension, B=boundary)
            X2 = dnn_obj.get_random_point(input_dimension, B=boundary)
            Xi = X2-X1

        return -1, None, None, None

    return filter_Xi

###
# Layer1 signature recovery.
###

def attack1_improve_signature_and_recover_bj(dnn_obj, target_zone, epsilon, radius=1):
    '''
    Improvement of the neuron's signature using adjacent linear zones.
    '''

    if target_zone.patched: # Avoid double patching :>
        return

    input_dimension = dnn_obj.get_input_dimension()
    original_signature = target_zone.get_hyperplan_signature()
    layer0, layer0_inv = get_func_composite(dnn_obj, 1)

    if cfg.dbg_layer1:
        print(f"[debug] attack1.improve_signature_and_recover_bj: Working on {original_signature}")

    V = dnn_obj.create_point(list(original_signature))
    V /= V.norm()

    Ei = [ dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(i, input_dimension))) for i in range(input_dimension) ]

    M1 = None
    M2 = None

    #################################################### TODO A FINIR DE PATCHER #########################

    # Adds a blacklist to avoid reusing the same points over and over again.
    points = target_zone.get_points(reject_blacklisted=True)
    if len(points) == 0:
        points = [ dnn_obj.get_random_point_of_hyperplan2([original_signature,0], low_boundary=16, high_boundary=4096) for i in range(8) ]
    ####################################################

    _, invert_layer0 = get_func_composite(dnn_obj, 1)
    invert_function = invert_layer0

    for X0 in points:

        for idx in range(1,input_dimension):

            nr_attempts = 256
            coef = 0.1

            for i in range(nr_attempts):

                Xi = X0 - coef*i*V

                df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0], inverse_function=invert_function)
                df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[idx], inverse_function=invert_function)
                print(df2_x1/df2_x0)

                if df3_x0 == 0 or df2_x0 == 0:
                    M1, B1 = get_linear_function(dnn_obj, layer0(Xi), radius=radius)
                    if not M1:
                        continue
                    if cfg.dbg_layer1:
                        print(f"[debug] attack1.improve_signature: found a point in the linear area (1/2) after {i} attempts")
                        print(f"[debug] attack1.improve_signature: F1: M={M1} B={B1}")
                    # ~ X1 = Xi
                    break

                if (df2_x1/df2_x0) < 0:
                    continue

                v0b = dnn_obj.cbrt(df3_x1/df3_x0)
                v1b = dnn_obj.sqrt(df2_x1/df2_x0)

                if v0b == 1.0 or v1b == 1.0:
                    M1, B1 = get_linear_function(dnn_obj, layer0(Xi), radius=radius)
                    if not M1:
                        continue
                    if cfg.dbg_layer1:
                        print(f"[debug] attack1.improve_signature: found a point in the linear area (2/2) after {i} attempts")
                        print(f"[debug] attack1.improve_signature: F1: M={M1} B={B1}")
                    # ~ X1 = Xi
                    break

            if M1 is None:
                target_zone.add_blacklist(X0)
                continue

            for i in range(nr_attempts):

                Xi = X0 + i*coef*V

                df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0], inverse_function=invert_function)
                df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[idx], inverse_function=invert_function)

                if df3_x0 == 0 or df2_x0 == 0:
                    M2, B2 = get_linear_function(dnn_obj, layer0(Xi), radius=radius)
                    if not M2:
                        continue
                    if cfg.dbg_layer1:
                        print(f"[debug] attack1.improve_signature: found a point in the linear area (1/2) after {i} attempts")
                        print(f"[debug] attack1.improve_signature: F2: M={M2} B={B2}")
                    # ~ X2 = Xi
                    break

                if (df2_x1/df2_x0) < 0:
                    continue

                v0b = dnn_obj.cbrt(df3_x1/df3_x0)
                v1b = dnn_obj.sqrt(df2_x1/df2_x0)

                if v0b == 1.0 or v1b == 1.0:
                    M2, B2 = get_linear_function(dnn_obj, layer0(Xi), radius=radius)
                    if not M2:
                        continue
                    if cfg.dbg_layer1:
                        print(f"[debug] attack1.improve_signature: found a point in the linear area (2/2) after {i} attempts")
                        print(f"[debug] attack1.improve_signature: F2: M={M2} B={B2}")
                    # ~ X2 = Xi
                    break

            if M2 is None:
                target_zone.add_blacklist(X0)
                continue

            if (M2[0]-M1[0]) == 0.0:
                target_zone.add_blacklist(X0)
                continue

            new_signature = [ 1 ]
            for i in range(1,input_dimension):
                ai = convert_to_float64((M2[i]-M1[i])/(M2[0]-M1[0]))
                new_signature.append(ai)

            # We now need to check that this signature is consistent.
            count = 0
            for i in range(input_dimension):
                if np.abs(new_signature[i]-original_signature[i]) < 1e-4:
                    count += 1

            if count != input_dimension:
                if cfg.dbg_layer1:
                    print(f"[debug] attack1.improve_signature: rejecting {new_signature}")
                    target_zone.add_blacklist(X0)
                    continue

            if cfg.dbg_layer1:
                print(f"[debug] attack1.improve_signature: successfully improved {original_signature}")

            new_bj = convert_to_float64((B2-B1)/(M2[0]-M1[0]))
            if cfg.dbg_layer1:
                print(f"[debug] attack1.improve_signature: successfully found bij:{new_bj}")

            target_zone.set_hyperplan_signature(new_signature)
            target_zone.set_hyperplan_bj(new_bj)
            target_zone.patched=True
            return

    if cfg.dbg_layer1:
        print(f"[debug] attack1.improve_signature: failed to improve {new_signature}")
    return

def attack1_improve_signature(dnn_obj, candidate_zone, epsilon):

    layer0, layer0_inv = get_func_composite(dnn_obj, 1)
    neuron_signature = candidate_zone.get_neuron_signature()
    if neuron_signature:
        return

    hyperplan_signature = candidate_zone.get_hyperplan_signature()
    # ~ print("------------------")
    # ~ input_dimension = dnn_obj.get_input_dimension()
    # ~ Ei = [ dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(i, input_dimension))) for i in range(input_dimension) ]
    # ~ for original_Yi in candidate_zone.get_points():
        # ~ Xi = original_Yi#layer0(original_Yi)
        # ~ # Fast_sieving, should be a function in siever.py
        # ~ local_sig = [1]

        # ~ for idx in range(1,input_dimension):
            # ~ df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0], inverse_function=None)
            # ~ df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[idx], inverse_function=None)

            # ~ if df3_x0 == 0 or df2_x0 == 0:
                # ~ local_sig.append(0)
                # ~ break

            # ~ if (df2_x1/df2_x0) < 0:
                # ~ local_sig.append(0)
                # ~ break

            # ~ v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            # ~ v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            # ~ if v0b == 1.0 or v1b == 1.0:
                # ~ local_sig.append(0)
                # ~ break

            # ~ local_sig.append(v1b)

        # ~ if len(local_sig) != input_dimension:
            # ~ return

        # ~ print("LOCAL", local_sig)
    # ~ return

    nlzone = NonLinearZone([], classification=NLZONE_CURRENT_LAYER_SIG_HOLDER)
    nlzone.set_candidate_threshold(2)
    nlzone.set_hyperplan_signature(hyperplan_signature)
    peeloff_points = candidate_zone.get_points()
    # ~ original_points = [ layer0(point) for point in peeloff_points ]
    nlzone.set_points(peeloff_points)
    attack1_improve_signature_and_recover_bj(dnn_obj, nlzone, epsilon)

def hyperplan_handler(hyperplan_signature, additional_params=None):
    '''
    A specific hyperplan handler that reduces the precision of the hyperplan's
    coefficients. Doing that allow to collide faster.
    '''
    def reduce_coef(c,nbr_decimal=12):
        return int(c*(10**nbr_decimal))/(10**nbr_decimal)

    def reduce_coef2(c,threshold=1e-15):
        if np.abs(c) < threshold:
            return 0
        else:
            return c

    new_hyperplan_signature1 = [ reduce_coef(hyperplan_signature[i], nbr_decimal=6) for i in range(len(hyperplan_signature)) ]
    hyperplan_signature = new_hyperplan_signature1
    new_hyperplan_signature2 = [ reduce_coef2(hyperplan_signature[i]) for i in range(len(hyperplan_signature)) ]
    hyperplan_signature = new_hyperplan_signature2
    return hyperplan_signature

def attack1_recover_signatures(dnn_obj, layer_id, epsilon, nr_attempts, boundary, candidate_threshold=2, siever=None):
    '''
    Find the layer 1 signatures.
    Works in LP/HP.
    '''

    assert layer_id == 1
    nl_zones = NonLinearZones(dnn_obj=dnn_obj, debug=cfg.dbg_nlzones, layer_id=1)
    nl_zones.set_dnn(dnn_obj)
    nl_zones.set_candidate_threshold(candidate_threshold)

    if not siever:
        print("[+] Creating a new Siever object")
        siever = Siever(dnn_obj)
    else:
        print(f"[+] Using {siever.name} database")
        current_nlz_candidates = siever.get_nl_zones()
        nl_zones.append(current_nlz_candidates)
        nl_zones.update_classification()
        print(f"\t-> NL zones: {len(nl_zones)}")

    _, invert_layer0 = get_func_composite(dnn_obj, 1)
    filter_Xi = create_filter_Xi(1)
    siever.add_peeloff_handler(filter_Xi, additional_params=(dnn_obj, invert_layer0, boundary))
    if not dnn_obj.is_HP:
        siever.add_hyperplan_handler(hyperplan_handler, None)

    while 1:

        print(f"[+] Sieving signature candidates using {BRIGHT(256)} random points (boundary set to {BRIGHT(boundary)})")
        t1 = time.time()
        new_nl_zones_candidates, _ = siever.run(nr_attempts, boundary, epsilon)
        t2 = time.time()
        boundary *= 4
        if boundary > 8192*16:
            boundary = 4

        print(f"\t-> Found {BRIGHT(len(new_nl_zones_candidates))} new NL zones candidates in {(t2-t1):.2f}s")
        nl_zones.append(new_nl_zones_candidates)
        nl_zones.update_classification()

        ###########################
        nl_zones.display(apply_color, lower_threshold=NLZONE_SIG_HOLDER)
        current_candidates = nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
        for candidate_zone in current_candidates:
            attack1_improve_signature(dnn_obj, candidate_zone, epsilon)
        ###########################

        cheat_layer1_signature_recovery(dnn_obj, nl_zones)
        # ~ nl_zones.display(apply_color, lower_threshold=NLZONE_SIG_CANDIDATE)
