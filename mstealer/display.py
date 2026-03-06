#!/usr/bin/env python3

import sys
import numpy as np

# Color
from colorama import Style
from colorama import init as colorama_init
from pyfiglet import Figlet

# Local API.
sys.path.append(".")
from libDNN import convert_to_float64
from nlzone import NLZONE_SIG_HOLDER, NLZONE_CURRENT_LAYER_SIG_HOLDER
from nlzone import NLZONE_OTHER_LAYER_SIG_HOLDER, NLZONE_SIG_CANDIDATE

# Configuration
sys.path.append("./mstealer")
from mstealer.config import GlobalConfig
cfg = GlobalConfig()

from mstealer.libDNN import hamming_weight

###
# Color / basic display API.
###

def get_sign_as_str(x):
    if x > 0:
        return '+'
    elif x < 0:
        return '-'
    else:
        return '?'

# If --color is not set
def apply_no_color_handler(s1, s2, no_reset=False):
    return s1

def apply_color_handler(s1, s2, no_reset=False):
    if no_reset:
        return f"{s2}{s1}"
    else:
        return f"{s2}{s1}{Style.RESET_ALL}"

def apply_color(s1, s2, no_reset=False):
    if cfg.with_color:
        return apply_color_handler(s1, s2, no_reset=no_reset)
    else:
        return apply_no_color_handler(s1, s2, no_reset=no_reset)

def BRIGHT(x):
    return apply_color(x,Style.BRIGHT)

def cheat_print_no_color(*args):
    print("[ CHEAT ] "+" ".join(map(str,args)))

def cheat_print_with_color(*args):
    PURPLE = '\033[48;5;5m'
    PURPLE = '\033[95m'
    RESET = '\033[0m'
    print(PURPLE + "".join(map(str,args)) + RESET)

def cheat_print(*args):
    if cfg.with_color:
        return cheat_print_with_color(*args)
    else:
        return cheat_print_no_color(*args)

def stats_print_no_color(*args):
    print("[ STATS ] "+" ".join(map(str,args)))

def stats_print_with_color(*args):
    ORANGE = '\033[38;2;255;165;0m'
    RESET = '\033[0m'
    print(ORANGE + "".join(map(str,args)) + RESET)

def stats_print(*args):
    if cfg.with_color:
        return stats_print_with_color(*args)
    else:
        return stats_print_no_color(*args)

# TODO: to relocate.
def truncate_signature(sig, maximum=5):
    if len(sig) > maximum:
        L = [ str(sig[i]) for i in range(maximum) ]
        s = ", ".join(L)
        return f"[{s},...]"
    else:
        return sig

###
# Cheat API.
###

def cheat_layer0_signature_recovery_HP(dnn_obj, nlzones, fast_mode=False):
    """
    Basically from time to time we may need to debug our code and to help
    with the task, this function cheats and have a look at the real model.
    Obviously this function is only meant to be used for debugging purpose
    and should not be used when validating an attack.
    """
    if not cfg.with_cheat:
        return

    cheat_print("--------------- [ CHEAT ] ---------------")
    real_signatures = list(map(lambda x: x[0], dnn_obj.get_signatures(0)))
    real_a0 = list(map(lambda x: convert_to_float64(x[0][0]), dnn_obj.get_neurons(0)))
    real_signatures2 = []
    for original_sig in real_signatures:
        converted_sig = [ convert_to_float64(original_sig[k]) for k in range(len(original_sig)) ]
        real_signatures2.append(converted_sig)

    candidates_zones = nlzones.get_zones_of_type(NLZONE_SIG_HOLDER)
    cheat_print("Candidates:")
    if len(candidates_zones) == 0:
        cheat_print("\t[Currently empty]")
    else:
        for i, candidate_zone in enumerate(candidates_zones):
            sig = candidate_zone.get_neuron_signature()
            sign = candidate_zone.get_neuron_sign()
            sign_str = get_sign_as_str(sign)
            if sig in real_signatures2:
                idx = real_signatures2.index(sig)
                real_sign_str = get_sign_as_str(real_a0[idx])
                if sign_str == '?':
                    diag = ""
                else:
                    if real_sign_str == sign_str:
                        diag = "(OK) "
                    else:
                        diag = "(FAILURE)"
                res = f"[ LAYER_0, sign:{real_sign_str} {diag}]"
            else:
                res = ""
            cheat_print(f"\t[{i}] Sig: {sig} ({sign_str})\t{apply_color(res,Style.BRIGHT)}")

    cheat_print("Blacklist:")
    sigs = nlzones.get_neurons_signatures_of_type(NLZONE_OTHER_LAYER_SIG_HOLDER)
    if len(sigs) == 0:
        cheat_print("\t[Currently empty]")
    else:
        for i, sig in enumerate(sigs):
            res = "FAILURE" if sig in real_signatures2 else "OK"
            cheat_print(f"\t[{i}] Sig: {sig}\t{apply_color(res,Style.BRIGHT)}")

    cheat_print("Whitelist:")
    sigs = nlzones.get_neurons_signatures_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
    if len(sigs) == 0:
        cheat_print("\t[Currently empty]")
    else:
        for i, sig in enumerate(sigs):
            res = "OK" if sig in real_signatures2 else "FAILURE"
            cheat_print(f"\t[{i}] Sig: {sig}\t{apply_color(res,Style.BRIGHT)}")
    cheat_print("-----------------------------------------")

def cheat_layer0_signature_recovery_LP(dnn_obj, nlzones, fast_mode=False):
    """
    Basically from time to time we may need to debug our code and to help
    with the task, this function cheats and have a look at the real model.
    Obviously this function is only meant to be used for debugging purpose
    and should not be used when validating an attack.
    """
    if not cfg.with_cheat:
        return

    cheat_print("--------------- [ CHEAT ] ---------------")
    real_signatures = list(map(lambda x: x[0], dnn_obj.get_signatures(0)))
    real_a0 = list(map(lambda x: convert_to_float64(x[0][0]), dnn_obj.get_neurons(0)))
    real_signatures2 = []
    for original_sig in real_signatures:
        converted_sig = [ convert_to_float64(original_sig[k]) for k in range(len(original_sig)) ]
        real_signatures2.append(converted_sig)

    detection_candidates = {}
    detection_wl = {}
    candidates_zones  = nlzones.get_zones_of_type(NLZONE_SIG_HOLDER)
    candidates_zones += nlzones.get_zones_of_type(NLZONE_SIG_CANDIDATE)
    cheat_print("Candidates:")
    if len(candidates_zones) == 0:
        cheat_print("\t[Currently empty]")
    else:
        signatures = [ candidate_zone.get_neuron_signature() for candidate_zone in candidates_zones ]
        results = dnn_obj.find_signature2(signatures, 0, truncation=nlzones.truncation)
        for i, candidate_zone in enumerate(candidates_zones):
            sig = candidate_zone.get_neuron_signature()
            sign = candidate_zone.get_neuron_sign()
            sign_str = get_sign_as_str(sign)
            res = ""
            if not fast_mode:
                sig_idx, _, correlation = dnn_obj.find_signature(sig, 0)
                sig_idx, _, distance = results[i]
                distance = results[i][2]
                if correlation < 1e-3 or distance <= 10:
                    if sig_idx not in detection_candidates.keys():
                        detection_candidates[sig_idx] = 0
                    detection_candidates[sig_idx] += 1
                    real_sign_str = get_sign_as_str(real_a0[sig_idx])
                    if sign_str == '?':
                        diag = ""
                    else:
                        if real_sign_str == sign_str:
                            diag = "(OK) "
                        else:
                            diag = "(FAILURE)"
                    res = f"[ n^0_{sig_idx}, sign:{real_sign_str} {diag} ] corr:{correlation:.3e} distance:{distance}, occurences:{len(candidate_zone)}"
            cheat_print(f"\t[{i}] Sig: {truncate_signature(sig)} ({sign_str})\t{BRIGHT(res)}")
            print("\t\t",results[i][0],results[i][1][:5],results[i][2])

    cheat_print("Blacklist:")
    sigs = nlzones.get_neurons_signatures_of_type(NLZONE_OTHER_LAYER_SIG_HOLDER)
    if len(sigs) == 0:
        cheat_print("\t[Currently empty]")
    else:
        for i, sig in enumerate(sigs):
            sig_idx, _, correlation = dnn_obj.find_signature(sig, 0)
            if correlation < 1e-3:
                res = f"FAILURE? (corr:{correlation} with {sig_idx})"
            else:
                res = "OK"
            cheat_print(f"\t[{i}] Sig: {truncate_signature(sig)}\t{BRIGHT(res)}")

    cheat_print("Whitelist:")
    sigs = nlzones.get_neurons_signatures_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
    if len(sigs) == 0:
        cheat_print("\t[Currently empty]")
    else:
        for i, sig in enumerate(sigs):
            sig_idx, orig_sig, correlation = dnn_obj.find_signature(sig, 0)
            if correlation < 1e-3:
                if sig_idx not in detection_wl.keys():
                    detection_wl[sig_idx] = 0
                detection_wl[sig_idx] += 1
                err = 0.0
                for j in range(1, len(orig_sig[0])):
                    err += np.abs(orig_sig[0][j]-sig[j])
                err /= (len(orig_sig[0])-1)
                res = f"OK (sig:{sig_idx}, corr:{correlation:.3e}, err={err:.3e})"
            else:
                res = "FAILURE?"
            cheat_print(f"\t[{i}] Sig: {truncate_signature(sig)}\t{BRIGHT(res)}")
    if not fast_mode:
        cheat_print(f"\nTotal sigs located: {len(set(detection_wl.keys()))}/{len(real_signatures)}")
        missing_elts = [i for i in range(len(real_signatures)) if i not in list(detection_wl.keys())]
        cheat_print(f"Missing: {missing_elts}")

        # Only for benchmarks
        nr_neurons_recovered = len(set(detection_wl.keys()))
        nr_neurons_layer = len(real_signatures)
        nr_params_layer = len(real_signatures[0]) * nr_neurons_layer + nr_neurons_layer
        nr_parameters_recovered = len(real_signatures[0]) * nr_neurons_recovered + nr_neurons_layer
        cheat_print(f"\nStats:")
        cheat_print(f"stats.cheat.nr_neurons_extracted: {nr_neurons_recovered}")
        cheat_print(f"stats.cheat.nr_params_extracted: {nr_parameters_recovered}")
        cheat_print(f"stats.cheat.nr_neurons_layer: {nr_neurons_layer}")
        cheat_print(f"stats.cheat.nr_params_layer: {nr_params_layer}")
        cheat_print("-----------------------------------------")

def cheat_layer0_signature_recovery(dnn_obj, nlzones, fast_mode=False):
    '''
    Merely a skeleton for more specific functions.
    '''
    if dnn_obj.is_HP:
        cheat_layer0_signature_recovery_HP(dnn_obj, nlzones, fast_mode=fast_mode)
    else:
        cheat_layer0_signature_recovery_LP(dnn_obj, nlzones, fast_mode=fast_mode)

def cheat_layer0_bij_recovery(dnn_obj, nlzones, current_layer):
    if cfg.with_cheat:
        cheat_print("--------------- [ CHEAT ] ---------------")
        cheat_print(f"Current bij candidates for layer {current_layer}:")
        nij = dnn_obj.get_neurons(current_layer)
        for zone in nlzones:
            if zone.get_classification() != NLZONE_CURRENT_LAYER_SIG_HOLDER:
                continue
            sig = zone.get_neuron_signature()
            sig_idx, _, _ = dnn_obj.find_signature(sig, current_layer)
            original_bij = convert_to_float64(nij[sig_idx][1] / nij[sig_idx][0][0])
            current_bij = zone.get_neuron_bj()
            if current_bij is not None:
                err = np.abs(original_bij-current_bij)
                cheat_print(f"\tb{sig_idx},j: {current_bij}, real: {original_bij}, err:{BRIGHT(err)}")
            else:
                cheat_print(f"\tb{sig_idx},j: {BRIGHT('[ not recovered ]')}")
        cheat_print("-----------------------------------------")

def cheat_layer0_a0_recovery(dnn_obj, nlzones, current_layer):
    """
    Basically from time to time we may need to debug our code and to help
    with the task, this function cheats and have a look at the real model.
    Obviously this function is only meant to be used for debugging purpose
    and should not be used when validating an attack.
    """
    if cfg.with_cheat:
        cheat_print("--------------- [ CHEAT ] ---------------")
        cheat_print(f"Current a0 candidates for layer {current_layer}:")
        nij = dnn_obj.get_neurons(current_layer)
        for i, zone in enumerate(nlzones):
            if zone.get_classification() != NLZONE_CURRENT_LAYER_SIG_HOLDER:
                continue
            sig = zone.get_neuron_signature()
            sig_idx, orig_sig, _ = dnn_obj.find_signature(sig, current_layer)
            original_a0 = convert_to_float64(nij[sig_idx][0][0])
            current_a0 = zone.get_neuron_a0()
            if current_a0 is not None:
                err = np.abs(np.abs(original_a0)-np.abs(current_a0))
                cheat_print(f"\ta{sig_idx},0: {current_a0}, real: {original_a0}, err:{apply_color(err,Style.BRIGHT)}")
            else:
                cheat_print(f"\ta{sig_idx},0: {apply_color('[ not recovered ]',Style.BRIGHT)}")
        cheat_print("-----------------------------------------")

def cheat_layer1_signature_recovery(dnn_obj, nlzones):
    """
    Basically from time to time we may need to debug our code and to help
    with the task, this function cheats and have a look at the real model.
    Obviously this function is only meant to be used for debugging purpose
    and should not be used when validating an attack.
    """
    if not cfg.with_cheat:
        return

    cheat_print("--------------- [ CHEAT ] ---------------")
    real_signatures = list(map(lambda x: x[0], dnn_obj.get_signatures(1)))
    real_signatures2 = list(map(lambda x: x[0], dnn_obj.get_signatures(2)))

    cheat_print("Layer1:")
    for i, sig in enumerate(real_signatures):
        real_sig = [ convert_to_float64(sig[i]) for i in range(len(sig)) ]
        cheat_print(f"\t[{i}] Sig: {real_sig}")

    cheat_print("Layer2:")
    for i, sig in enumerate(real_signatures2):
        real_sig = [ convert_to_float64(sig[i]) for i in range(len(sig)) ]
        cheat_print(f"\t[{i}] Sig: {real_sig}")

    cheat_print("-----------------------------------------")

def cheat_layerN_signature_recovery_unmasking(dnn_obj, nlzones):
    """
    Basically from time to time we may need to debug our code and to help
    with the task, this function cheats and have a look at the real model.
    Obviously this function is only meant to be used for debugging purpose
    and should not be used when validating an attack.
    """
    if not cfg.with_cheat:
        return

    cheat_print("--------------- [ CHEAT ] ---------------")
    real_signatures = list(map(lambda x: x[0], dnn_obj.get_signatures(1)))
    real_signatures2 = list(map(lambda x: x[0], dnn_obj.get_signatures(2)))

    cheat_print("Layer1:")
    for i, sig in enumerate(real_signatures):
        real_sig = [ convert_to_float64(sig[i]) for i in range(len(sig)) ]
        cheat_print(f"\t[{i}] Sig: {real_sig}")

    cheat_print("Layer2:")
    for i, sig in enumerate(real_signatures2):
        real_sig = [ convert_to_float64(sig[i]) for i in range(len(sig)) ]
        cheat_print(f"\t[{i}] Sig: {real_sig}")

    cheat_print("-----------------------------------------")

def cheat_layerN_signature_recovery_peeloff(dnn_obj, nlzones, current_layer, fast_mode=False):
    """
    Basically from time to time we may need to debug our code and to help
    with the task, this function cheats and have a look at the real model.
    Obviously this function is only meant to be used for debugging purpose
    and should not be used when validating an attack.
    TODO: The code should be refactored.
    """
    if not cfg.with_cheat:
        return

    cheat_print("--------------- [ CHEAT ] ---------------")
    real_signatures = list(map(lambda x: x[0], dnn_obj.get_signatures(current_layer)))

    cheat_print(f"Targeted layer-{BRIGHT(current_layer)}:")
    for i, sig in enumerate(real_signatures):
        real_sig = [ convert_to_float64(sig[i]) for i in range(len(sig)) ]
        cheat_print(f"\t[{i}] Sig: {real_sig}")

    def fusion_moyenne_masquee(group):
        # Not the best function, should be replaced.
        if not group:
            return None
        # On transforme les 0 en NaN pour utiliser nanmean
        arr = np.array(group).copy()
        arr[arr == 0] = np.nan
        # Calcule la moyenne en ignorant les NaN. Si tout est NaN, renvoie 0.
        result = np.nanmean(arr, axis=0)
        return np.nan_to_num(result).tolist() # Remet 0 si aucune donnée n'était dispo

    cheat_print("\nPartial signatures:")
    detection_neurons = {}
    recovered_neurons1 = [ [] for i in range(len(real_signatures)) ]
    partial_sigs = nlzones.get_neurons_signatures_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
    if len(partial_sigs) == 0:
        cheat_print("\t[Currently empty]")
    else:
        for i, partial_sig in enumerate(partial_sigs):
            sig_idx, orig_sig, correlation = dnn_obj.find_partial_signature(partial_sig, current_layer)

            if correlation < 1e-3:
                if sig_idx not in detection_neurons.keys():
                    detection_neurons[sig_idx] = 0

                detection_neurons[sig_idx] += 1
                recovered_neurons1[sig_idx].append(partial_sig)

                err = 0.0
                for j in range(1, len(orig_sig[0])):
                    if partial_sig[j]:
                        err += np.abs(orig_sig[0][j]-partial_sig[j])
                err /= (len(orig_sig[0])-1)
                res = f"OK (sig:{sig_idx}, corr:{correlation:.3e}, err={err:.3e})"
            else:
                res = "FAILURE?"
            cheat_print(f"\t[{i}] Sig: {truncate_signature(partial_sig)}\t{BRIGHT(res)}")

    recovered_sigs2 = []
    for i, group in enumerate(recovered_neurons1):
        recovered_sigs2.append(fusion_moyenne_masquee(group))

    cheat_print("\nRecovered signatures:")
    nr_non_zero_coefs = 0
    nr_coefs = len(real_signatures)*len(real_signatures[0])
    for i,recovered_sig in enumerate(recovered_sigs2):
        if recovered_sig:
            nr_non_zero_coefs += hamming_weight(recovered_sig)
            sig_idx, orig_sig, correlation = dnn_obj.find_partial_signature(recovered_sig, current_layer)
            if correlation < 1e-3:
                res = f"OK (sig:{sig_idx}, corr:{correlation:.3e})"
            else:
                res = ""
            cheat_print(f"\t[{i}] {recovered_sig} {BRIGHT(res)}")

    detection_neurons2 = {}
    recovered_neurons1b = [ [] for i in range(len(real_signatures)) ]
    partial_sigs2  = nlzones.get_neurons_signatures_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
    partial_sigs2 += nlzones.get_hyperplan_signatures_of_type(NLZONE_SIG_HOLDER)

    for i, partial_sig in enumerate(partial_sigs2):
        sig_idx, orig_sig, correlation = dnn_obj.find_partial_signature(partial_sig, current_layer)

        if correlation < 1e-3:
            if sig_idx not in detection_neurons2.keys():
                detection_neurons2[sig_idx] = 0

            detection_neurons2[sig_idx] += 1
            recovered_neurons1b[sig_idx].append(partial_sig)

            err = 0.0
            for j in range(1, len(orig_sig[0])):
                if partial_sig[j]:
                    err += np.abs(orig_sig[0][j]-partial_sig[j])
            err /= (len(orig_sig[0])-1)
            res = f"OK (sig:{sig_idx}, corr:{correlation:.3e}, err={err:.3e})"

    recovered_sigs3 = []
    for i, group in enumerate(recovered_neurons1b):
        recovered_sigs3.append(fusion_moyenne_masquee(group))

    cheat_print("\nExpected signatures:")
    nr_non_zero_coefs2 = 0
    nr_coefs = len(real_signatures)*len(real_signatures[0])
    for i,recovered_sig in enumerate(recovered_sigs3):
        if recovered_sig:
            nr_non_zero_coefs2 += hamming_weight(recovered_sig)
            sig_idx, orig_sig, correlation = dnn_obj.find_partial_signature(recovered_sig, current_layer)
            if correlation < 1e-3:
                res = f"OK (sig:{sig_idx}, corr:{correlation:.3e})"
            else:
                res = ""
            cheat_print(f"\t[{i}] {recovered_sig} {BRIGHT(res)}")

    if not fast_mode:
        cheat_print(f"---\nSummary:")
        cheat_print(f"Nr of signatures identified: {len(set(detection_neurons.keys()))}/{len(real_signatures)}")
        missing_elts = [i for i in range(len(real_signatures)) if i not in list(detection_neurons.keys())]
        cheat_print(f"Unidentified signatures: {missing_elts}")
        cheat_print(f"Nr of weights recovered: {nr_non_zero_coefs} / {nr_coefs} ({nr_non_zero_coefs/nr_coefs*100:.2f}%)")
        cheat_print(f"---\nExpectations:")
        cheat_print(f"Nr of signatures detected: {len(set(detection_neurons2.keys()))}/{len(real_signatures)}")
        cheat_print(f"Nr of weights detected: {nr_non_zero_coefs2} / {nr_coefs} ({nr_non_zero_coefs2/nr_coefs*100:.2f}%)")

        nr_neurons_layer = len(real_signatures)
        cheat_print(f"---\nStats:")
        cheat_print(f"stats.cheat.nr_weights_layer: {nr_coefs}")
        cheat_print(f"stats.cheat.nr_neurons_identified: {len(set(detection_neurons2.keys()))}/{nr_neurons_layer}")
        cheat_print(f"stats.cheat.nr_weights_partially_recovered: {nr_non_zero_coefs2} / {nr_coefs} ({nr_non_zero_coefs2/nr_coefs*100:.2f}%")
        cheat_print(f"stats.cheat.nr_weights_fully_recovered: {nr_non_zero_coefs} / {nr_coefs} ({nr_non_zero_coefs/nr_coefs*100:.2f}%)")
        cheat_print(f"stats.cheat.nr_neurons_layer: {nr_neurons_layer}")
        cheat_print("-----------------------------------------")

    cheat_print("-----------------------------------------")

###
# Alt API.
###

def display_init(with_color):
    if with_color:
        cfg.with_color = True
        colorama_init()

def display_logo():
    """
    Just a cool logo implemented using a combination of ascii art and
    escape chars.
    """

    f = Figlet(font='slant')  # Tu peux essayer d'autres polices : 'big', 'banner', etc.
    ascii_art = f.renderText('model stealer')

    # ANSI codes for the color.
    if cfg.with_color:
        YELLOW = '\033[93m'
        RESET = '\033[0m'
        print(YELLOW + ascii_art + RESET)
    else:
        print(ascii_art)
