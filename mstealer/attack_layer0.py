#!/usr/bin/env python3

import sys
import os
import time
import signal
import numpy as np
from sklearn.linear_model import LinearRegression
# TODO: Bullet proof some API using mpmath.
# ~ from mpmath import *
# ~ mp.dps = 60

# To shutdown some error messages
# - Does not work in Arch Linux and ProtoBuf still complains.
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Internal API.
sys.path.append(".")
sys.path.append("./mstealer/backend/booster")
from mstealer.linearzone import LinearZones
from mstealer.nlzone import NonLinearZones
from mstealer.siever import Siever
from mstealer.nlzone import NLZONE_SIG_HOLDER, NLZONE_CURRENT_LAYER_SIG_HOLDER
from mstealer.nlzone import NLZONE_OTHER_LAYER_SIG_HOLDER, NLZONE_FIRST, NLZONE_SIG_CANDIDATE
from mstealer.nlzone import hamming_distance
from mstealer.libDNN import get_linear_function
from mstealer.libDNN import get_signature_correlation, convert_to_float64

# Configuration & display
from display import apply_color, BRIGHT
from display import cheat_layer0_signature_recovery
sys.path.append("./mstealer")
from mstealer.config import GlobalConfig
cfg = GlobalConfig()
from mstealer.stats import Stats
stats = Stats()
sys.path.append("./backend/booster")
import booster

gl_early_exit = False

def early_exit(signum, frame):
    global gl_early_exit
    print(f"[!] Signal {signum} received: end of the race!")
    gl_early_exit = True


###
# SVD method (Appendix A.)
###

def apply_signature(sig, pt): # TODO.
    s = 0
    assert len(pt) == len(sig)
    for i in range(len(pt)):
        s += sig[i]*pt[i]
    return s

def svd_detect_layerN_zones(nonlinear_zones, linear_zones, input_dimension, nr_neurons_layer0, nr_layerD=1e-3, rank_threshold=1e-13, sum_threshold=256):
    """
    At this point, we build a list of candidate signatures.
    We do not know if they belong to the layer0 or not yet but we only
    consider elements of type NLZONE_SIG_HOLDER.
    """

    nl_zones = nonlinear_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
    for nl_zone in nl_zones:
        assert nl_zone.get_neuron_signature() # Practically useless.

    B1 = {}
    B2 = {}
    for i in range(len(nl_zones)):
        B1[i] = []
        B2[i] = []

    for i, linear_zone in enumerate(linear_zones.get_zones()):

        Fi = linear_zone.get_Fi()
        Xi = linear_zone.get_Xi()
        assert len(Fi) == input_dimension # Practically useless.

        for j, nl_zone in enumerate(nl_zones):
            signature = nl_zone.get_neuron_signature()
            # ~ THRESHOLD = sum(map(lambda x: np.abs(x), Xi)) / len(Xi)
            sum_threshold = 128 #THRESHOLD/2 TODO. ADD A CHEAT CHECK.
            res = apply_signature(Xi, signature)
            # Very important safety measure!
            # Indeed most of the time the affine constant associated
            # with a signature is not super high therefore low |res|
            # could imply a messed up classification.
            if np.abs(res) < sum_threshold:
                if cfg.dbg_layer0:
                    print(f"[debug] svd.filter-layerN: Dropping this sample ({res})")
                continue
            if res > 0:
                B1[j].append(Fi)
            else:
                B2[j].append(Fi)

    Keep = []
    NoKeep = []

    target_dimension = min(input_dimension,nr_neurons_layer0)
    if cfg.dbg_layer0:
        print(f"[debug] svd.filter-layerN: target dimension is {target_dimension}")

    for j in range(len(nl_zones)):

        signature = nl_zones[j].get_neuron_signature()
        r1 = np.linalg.matrix_rank(B1[j])
        r2 = np.linalg.matrix_rank(B2[j])

        # This is the easiest case to deal with.
        # If we successfully detect an (input_dim,input_dim) and
        # if the network is not expanding (VERY IMPORTANT) then
        # we have detected a signature that is not related to the
        # layer0.
        if (r1+r2) == (target_dimension*2):
            if cfg.dbg_layer0:
                print(f"[debug] svd.filter-layerN: sig_{j}:{nl_zones[j].get_signature()} ranks:({r1},{r2})")
            nl_zones[j].set_classification(NLZONE_OTHER_LAYER_SIG_HOLDER)
            NoKeep.append(nl_zones[j])

        # If this is not the case then we absolutely need one of the
        # dimension to be the input_dim otherwise there is no deterministic
        # way to use correctly r1 > r2.
        # Sometimes it just won't work so an easy way is .... TODO.
        else:
            if r1 > r2:
                new_sign = 1
                sign_str = '+'
            elif r1 < r2:
                new_sign = -1
                sign_str = '-'
            else:
                new_sign = 0
                sign_str = '?'

            if cfg.dbg_layer0:
                print(f"[debug] svd.filter-layerN: sig_{j}:{nl_zones[j].get_neuron_signature()} ranks:({r1},{r2}) sign:{sign_str}")

            if new_sign == 0:
                if cfg.dbg_layer0:
                    print("[debug] svd.filter-layerN: Worthless case, bailing.")
                continue

            if r1 == target_dimension or r2 == target_dimension:
                old_sign = nl_zones[j].get_neuron_sign()
                if old_sign:
                    if old_sign != new_sign:
                        if cfg.dbg_layer0:
                            print(f"[debug] svd.filter-layerN: Sign assignment contradiction detected! ({old_sign} vs {new_sign}) [DISCARDED]")
                        nl_zones[j].set_classification(NLZONE_OTHER_LAYER_SIG_HOLDER)
                        NoKeep.append(nl_zones[j])
                else:
                    if cfg.dbg_layer0:
                        print(f"[debug] svd.filter-layerN: Sign assignment seems fine! ({old_sign} vs {new_sign}) [KEPT]")
                    nl_zones[j].set_neuron_sign(new_sign)
                    Keep.append(nl_zones[j])
            else:
                if cfg.dbg_layer0:
                    print(f"[debug] svd.filter-layerN: Keeping temporary sign ({new_sign}) in wait_list.")
                nl_zones[j].set_sign_into_list(new_sign)
                Keep.append(nl_zones[j])

    return Keep, NoKeep # TODO. Finish to design the end of that API.

def svd_do_linear_regression(dnn_obj, nl_zones, linear_zones, nr_neurons_layer0, nr_attempts_per_zone=2, mask=[], weight_canceler_threshold=1e-15):
    """
    TODO.
    """

    if dnn_obj.is_HP:
        sensitivity=1e-27
    else:
        sensitivity=1e-15

    # Watch out for bugs!
    for nl_zone in nl_zones:
        assert(nl_zone.get_neuron_signature())
        assert(nl_zone.get_neuron_sign())

    # Artificially get rid of one the signature if required by
    # setting its sign to 0 (when it should be 1 or -1).
    sign_array = [ nl_zone.get_neuron_sign() for nl_zone in nl_zones ]
    for i in range(len(mask)):
        sign_array[mask[i]]=0

    if cfg.dbg_layer0 and mask:
        print("[debug] svd.linear-regression: current target is", nl_zones[mask[i]].get_neuron_signature())

    eps_list = [1e-7, 1e-3, 1e-2]
    # TODO: Investigate Linear Zones & ReLU (there might be a bug).

    scores = []
    for linear_zone in linear_zones.get_zones():

        for _ in range(nr_attempts_per_zone):

            Y = []
            X = []
            X2i = []
            eps = np.random.choice(eps_list)

            nr_samples_per_zone = len(nl_zones)
            for i in range(nr_samples_per_zone):

                random_offset = linear_zone.get_vector_at_distance(i, eps)
                Xi = linear_zone.get_Xi()
                X1 = Xi
                X2 = Xi+random_offset
                X3 = Xi-random_offset
                Y1 = dnn_obj.F(X1)
                Y2 = dnn_obj.F(X2)
                Y3 = dnn_obj.F(X3)
                # Linearity check.
                q0 = (Y2+Y3)[0]/Y1[0]
                if not np.isclose(q0, 2.0, atol=sensitivity):
                    if cfg.dbg_layer0:
                        print(f"[debug] svd.linear-regression: q0 != 2.0 {q0}")
                    break

                Y.append((Y2-Y1)[0])
                X2i.append([X1,X2])
                Xj = []
                for j in range(len(nl_zones)):
                    x1a = dnn_obj.dot_product(nl_zones[j].get_neuron_signature(), X1)
                    x2a = dnn_obj.dot_product(nl_zones[j].get_neuron_signature(), X2)
                    x1b = np.max([sign_array[j]*x1a,0])
                    x2b = np.max([sign_array[j]*x2a,0])
                    delta = x2b-x1b
                    Xj.append(convert_to_float64(delta))
                X.append(Xj)

            assert len(X) == len(Y)

            model = LinearRegression(fit_intercept=False,tol=1e-17)
            if not X or not Y:
                print("[!] Error: incorrect data computed! Perhaps it's not as Linear as you thought?")
                return []

            reg = model.fit(X, Y)
            score = reg.score(X, Y)
            guessed_weights = reg.coef_
            weights2 = []
            for mm in range(len(guessed_weights)):
                if np.abs(guessed_weights[mm]) > weight_canceler_threshold:
                    weights2.append(guessed_weights[mm])
                else:
                    weights2.append(0)

            def get_weight(L):
                w = 0
                for elt in L:
                    if elt:
                        w+=1
                return w

            # If we add this constraint, a fake relation is less likely
            # to be found.
            if get_weight(weights2) >= nr_neurons_layer0:
                if cfg.dbg_layer0:
                    print("[debug] svd.linear-regression: dropping sample")
                continue

            if cfg.dbg_layer0:
                print(f"[debug] svd.linear-regression: score={score} with {len(X)} samples")
            scores.append(score)

    return scores

def svd_detect_layer0_zones(nl_zones, linear_zones, nr_neurons_layer0, nr_attempts_per_zone=2):
    """
    TODO.
    """

    assert nl_zones
    dnn_obj = nl_zones.dnn_obj

    nl_zones_with_sigs = nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
    current_nr_neurons_layer0 = len(nl_zones_with_sigs)
    nl_zones_with_sigs += nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
    print(f"[debug] svd.detect-layer0: called with {len(nl_zones_with_sigs)} nl_zones")
    assert current_nr_neurons_layer0 == 0

    # Very important we can and must eliminate all the nl_zones
    filtered_nl_zones = list(filter(lambda nl_zone: nl_zone.get_neuron_sign() != 0, nl_zones_with_sigs))
    if len(filtered_nl_zones) < nr_neurons_layer0:
        return 0

    score_list = []
    nr_new_layer0_signatures = 0
    nr_new_layerN_signatures = 0
    nl_zones = filtered_nl_zones

    for i in range(len(nl_zones)):
        if nl_zones[i].get_classification() == NLZONE_CURRENT_LAYER_SIG_HOLDER:
            score_list.append([])
            continue
        scores = svd_do_linear_regression(dnn_obj, nl_zones, linear_zones, nr_neurons_layer0, nr_attempts_per_zone=nr_attempts_per_zone, mask=[i])
        averaged_score = np.mean(scores)
        score_list.append([scores, averaged_score])
        if np.isclose(averaged_score, 1.0, rtol=1e-5):
            nr_new_layerN_signatures += 1
        else:
            nr_new_layer0_signatures += 1

    print(f"[debug] svd.detect-layer0: oracle detects {nr_new_layer0_signatures} layer0 signatures.")
    if nr_new_layer0_signatures != nr_neurons_layer0:
        print(f"[debug] svd.detect-layer0: We did not exactly detect #L0 ({nr_neurons_layer0}) signatures, results are not consistent.")
        return 0

    for i, elt in enumerate(score_list):
        if not elt or len(elt) == 0:
            continue
        scores, averaged_score = score_list[i]
        if np.isclose(averaged_score, 1.0, rtol=1e-5):
            print(f"[debug] svd.detect-layer0: {nl_zones[i].get_neuron_signature()} rejected (for now?) from layer0 with score:{averaged_score}")
        else:
            print(f"[debug] svd.detect-layer0: {nl_zones[i].get_neuron_signature()} validated in layer0 with score:{averaged_score}")
            nl_zones[i].set_classification(NLZONE_CURRENT_LAYER_SIG_HOLDER)

    return nr_new_layer0_signatures

def svd_contains_full_layer0(nl_zones, linear_zones, nr_neurons_layer0, nr_attempts_per_zone=2):
    '''
    This small routine returns True if we currently (even if not
    specifically identified) all the signatures of the layer0.
    '''

    assert nl_zones
    dnn_obj = nl_zones.dnn_obj

    nl_zones_with_sigs = nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
    nl_zones_with_sigs += nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)

    filtered_nl_zones = list(filter(lambda nl_zone: nl_zone.get_neuron_sign() != 0, nl_zones_with_sigs)) # the sign is mandatory but sometimes we cannot assign it yet!
    if len(filtered_nl_zones) < nr_neurons_layer0:
        print("[debug] svd.layer0 Not enough nl_zones for now!")
        return False

    scores = svd_do_linear_regression(dnn_obj, filtered_nl_zones, linear_zones, nr_neurons_layer0, nr_attempts_per_zone=nr_attempts_per_zone, mask=[])
    averaged_score = np.mean(scores)
    if cfg.dbg_layer0:
        print(f"[debug] svd.layer0 score:{averaged_score} {scores}")
    if not np.isclose(averaged_score, 1.0, rtol=1e-5):
        return False
    else:
        return True

###
# Layer0 detection.
###

def fast_siever(dnn_obj, Xi, hyperplan_signature, k, epsilon=0.1, alpha0=1e-2):

    input_dimension = dnn_obj.get_input_dimension()
    Ei = [ dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(i, len(Xi)))) for i in range(input_dimension) ]
    N = dnn_obj.create_point(hyperplan_signature)
    N /= N.norm()
    Xi += k*N
    r0 = np.random.randint(0, input_dimension)
    r1 = np.random.randint(0, input_dimension)
    df1_x0, df2_x0, _, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[r0]) # TODO: faster function?
    df1_x1, df2_x1, _, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[r1]) # TODO: faster function?
    # Linear zone?
    if df2_x0 == 0:
        return 0
    # 2 NL zones may be in conflict.
    if df2_x1/df2_x0 < 0:
        return 0
    v1b = dnn_obj.sqrt(df2_x1/df2_x0)
    # Another case of linear zone?
    if v1b == 1.0:
        return 0
    delta = np.abs(np.abs(hyperplan_signature[r1]/hyperplan_signature[r0])-v1b)
    if delta < alpha0:
        return 1
    else:
        # Too fuzzy
        return 0

def attack0_detect_layer0_hyperplans(dnn_obj, epsilon, layer0_candidate, wl_score=0.75, bl_score=0.25, nr_tests=16):
    '''
    This small function detects if a given hyperplan is (or not) part of
    the first layer using the `straight line` technique.
    '''

    hyperplan_signature = layer0_candidate.get_hyperplan_signature()
    hyperplan_bj = layer0_candidate.get_neuron_bj()
    if hyperplan_bj is None:
        return

    if cfg.dbg_layer0:
        print(f"[debug] attack0.detect_layer0: {hyperplan_signature} is within the layer0?")

    points = layer0_candidate.get_points()
    distances = []
    for point in points:
        d = dnn_obj.get_distance_point_to_hyperplan(point, (hyperplan_signature,hyperplan_bj))
        if cfg.dbg_layer0:
            print(f"[debug] attack0.detect_layer0: Xi:{point} is at {d} of the hyperplan")
        result = fast_siever(dnn_obj, point, hyperplan_signature, 0, alpha0=1e-3)
        if result == 1:
            distances.append(d)

    optimal_distance = np.mean(distances)
    if cfg.dbg_layer0:
        print(f"[debug] attack0.detect_layer0: starting the test campaign at distance {d} of the hyperplan")
    points = [ dnn_obj.get_random_point_of_hyperplan2((hyperplan_signature,hyperplan_bj),low_boundary=2048, high_boundary=4096) for k in range(nr_tests) ]
    score=0
    for p in points:
        results = []
        for i in range(2):
            k = ((-1)**i)*optimal_distance
            result = fast_siever(dnn_obj, p, hyperplan_signature, k, alpha0=1e-2)
            results.append(result)
        if sum(results) >= 1:
            score+=1
    score /= nr_tests
    if cfg.dbg_layer0:
        print(f"[debug] attack0.detect_layer0: final score is {score:.2f}")

    if score >= 0.75:
        if cfg.dbg_layer0:
            print(f"[debug] attack0.detect_layer0: No doubt, it's layer0 hyperplan since score >= {100*wl_score:.0f}%! score:{100*score:.2f}")
        layer0_candidate.set_classification(NLZONE_CURRENT_LAYER_SIG_HOLDER)
        return

    if score < 0.25:
        if cfg.dbg_layer0:
            print(f"[debug] attack0.detect_layer0: No doubt, it's _not_ a layer0 hyperplan since score <= {100*bl_score:.0f}%! score:{100*score:.2f}%")
        # ~ layer0_candidate.set_classification(NLZONE_OTHER_LAYER_SIG_HOLDER)
        return

###
# Layer0 signature recovery.
###

def compute_differentials_order_123_using_taylor(dnn_obj, Xi, EpsilonVec, nr_left_points=4):
    '''
    Computes DF(Xi)(Ei) where Ei is (0,0,...,1,0,..,0) a vector of the
    canonical base (with current_dim=i)
    Note: EpsilonVec's norm is related to the precision between points.
    '''

    assert nr_left_points == 4
    Yi = dnn_obj.F(Xi)

    f = []
    for i in range(nr_left_points):
        Xk = Xi-(nr_left_points-i)*EpsilonVec
        Yk = dnn_obj.F(Xk)
        f.append(Yk)
    f.append(Yi)
    for i in range(nr_left_points):
        Xk = Xi+(1+i)*EpsilonVec
        Yk = dnn_obj.F(Xk)
        f.append(Yk)

    # Formulas computed using:
    # https://web.media.mit.edu/~crtaylor/calculator.html
    i = nr_left_points
    h = EpsilonVec.norm()

    df3_xi = (1*f[i-3]-8*f[i-2]+13*f[i-1]+0*f[i+0]-13*f[i+1]+8*f[i+2]-1*f[i+3])/(8*1.0*h**3)
    df2_xi = (-1*f[i-2]+16*f[i-1]-30*f[i+0]+16*f[i+1]-1*f[i+2])/(12*1.0*h**2)
    df1_x1 = (1*f[i-2]-8*f[i-1]+0*f[i+0]+8*f[i+1]-1*f[i+2])/(12*1.0*h**1)

    return df1_x1[0], df2_xi[0], df3_xi[0]

def compute_differentials_order_123_with_richardson(dnn_obj, Xi, EpsilonVec, nr_left_points=4):
    '''
    Computes differentials using Richardson's method order1
    '''
    df1_x0_h, df2_x0_h, df3_x0_h = compute_differentials_order_123_using_taylor(dnn_obj, Xi, EpsilonVec)
    df1_x0_h2, df2_x0_h2, df3_x0_h2 = compute_differentials_order_123_using_taylor(dnn_obj, Xi, 0.5*EpsilonVec)
    return (4*df1_x0_h2 - df1_x0_h)/3, (4*df2_x0_h2 - df2_x0_h)/3, (4*df3_x0_h2 - df3_x0_h)/3

def compute_differentials_order_123_with_richardson2(dnn_obj, Xi, EpsilonVec, nr_left_points=4):
    '''
    Computes differentials using Richardson's method order2
    '''
    df1_x0_h, df2_x0_h, df3_x0_h = compute_differentials_order_123_with_richardson(dnn_obj, Xi, EpsilonVec)
    df1_x0_h2, df2_x0_h2, df3_x0_h2 = compute_differentials_order_123_with_richardson(dnn_obj, Xi, 0.5*EpsilonVec)
    return (4*df1_x0_h2 - df1_x0_h)/3, (4*df2_x0_h2 - df2_x0_h)/3, (4*df3_x0_h2 - df3_x0_h)/3

compute_differentials_order_123 = compute_differentials_order_123_with_richardson2
compute_differentials_order_123 = compute_differentials_order_123_using_taylor

def small_siever0(dnn_obj, Xi, Ei):
    '''
    Very fast primitive in to throw away the zones that have no
    potential for our search.
    '''

    df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0])
    df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[1])

    if df3_x0 == 0 or df2_x0 == 0:
        return 0, None

    if (df2_x1/df2_x0) < 0:
        return 1, None

    v0b = dnn_obj.cbrt(df3_x1/df3_x0)
    v1b = dnn_obj.sqrt(df2_x1/df2_x0)

    if v0b == 1.0 or v1b == 1.0:
        return 0, None

    delta = np.abs(np.abs(v0b)-v1b)
    return 2, (v0b, delta)

def __attack0_improve_signature_and_recover_bj_slow(dnn_obj, target_zone, epsilon, radius=1, nr_attempts=256, coef=0.1):
    '''
    Improvement of the neuron's signature using the ALZ (Adjacent Linear Zones).
    '''

    if target_zone.patched: # Avoid double patching :>
        return

    input_dimension = dnn_obj.get_input_dimension()
    original_signature = target_zone.get_neuron_signature()
    if cfg.dbg_layer0:
        print(f"[debug] attack0.improve_signature_and_recover_bj: Working on {original_signature}")

    V = dnn_obj.create_point(list(original_signature))
    if V.norm() == 0:
        return

    V /= V.norm()
    Ei = [ dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(i, input_dimension))) for i in range(input_dimension) ]

    M1 = None
    M2 = None

    # Adds a blacklist to avoid reusing the same points over and over again.
    points = [ (point, 0) for point in target_zone.get_points(reject_blacklisted=True) ]
    if len(points) == 0:
        if cfg.dbg_layer0:
            print("[debug] attack0.improve_signature_and_recover_bj: No points in the wait list...")

    nr_iterations_max = 256
    for i in range(nr_iterations_max):
        if len(points) >= 8:
            break
        Xi = dnn_obj.get_random_point_of_hyperplan2([original_signature,0], low_boundary=16, high_boundary=4096)
        # Special case for now, we avoid it.
        if Xi is None:
            break
        ret, x = small_siever0(dnn_obj, Xi, Ei)
        is_found=False
        if ret == 2 and x[1] <= 1e-3 and np.allclose(x[0], original_signature[1], atol=1e-2):
            is_found=True
            points.append((Xi,1))

    for X0,mode in points:

        if cfg.dbg_layerN:
            print(f"[debug] attack0.improve_signature: sieving from {X0}")

        for i in range(nr_attempts):

            Xi = X0 - coef*i*V

            df1_x0, df2_x0, df3_x0 = compute_differentials_order_123(dnn_obj, Xi, Ei[0])
            df1_x1, df2_x1, df3_x1 = compute_differentials_order_123(dnn_obj, Xi, Ei[1])

            if df3_x0 == 0 or df2_x0 == 0:
                M1, B1 = get_linear_function(dnn_obj, Xi, radius=radius)
                if not M1:
                    continue
                if cfg.dbg_layer0:
                    print(f"[debug] attack0.improve_signature_and_recover_bj: found a point in the linear area (1/2) after {i} attempts")
                    print(f"[debug] attack0.improve_signature_and_recover_bj: F1: M={M1} B={B1}")
                # ~ X1 = Xi
                break

            if (df2_x1/df2_x0) < 0:
                continue

            v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                M1, B1 = get_linear_function(dnn_obj, Xi, radius=radius)
                if not M1:
                    continue
                if cfg.dbg_layer0:
                    print(f"[debug] attack0.improve_signature_and_recover_bj: found a point in the linear area (2/2) after {i} attempts")
                    print(f"[debug] attack0.improve_signature_and_recover_bj: F1: M={M1} B={B1}")
                # ~ X1 = Xi
                break

        if M1 is None:
            if mode == 0:
                target_zone.add_blacklist(X0)
            continue

        for i in range(nr_attempts):

            Xi = X0 + i*coef*V

            df1_x0, df2_x0, df3_x0 = compute_differentials_order_123(dnn_obj, Xi, Ei[0])
            df1_x1, df2_x1, df3_x1 = compute_differentials_order_123(dnn_obj, Xi, Ei[1])

            if df3_x0 == 0 or df2_x0 == 0:
                M2, B2 = get_linear_function(dnn_obj, Xi, radius=radius)
                if not M2:
                    continue
                if cfg.dbg_layer0:
                    print(f"[debug] attack0.improve_signature_and_recover_bj: found a point in the linear area (1/2) after {i} attempts")
                    print(f"[debug] attack0.improve_signature_and_recover_bj: F2: M={M2} B={B2}")
                # ~ X2 = Xi
                break

            if (df2_x1/df2_x0) < 0:
                continue

            v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                M2, B2 = get_linear_function(dnn_obj, Xi, radius=radius)
                if not M2:
                    continue
                if cfg.dbg_layer0:
                    print(f"[debug] attack0.improve_signature_and_recover_bj: found a point in the linear area (2/2) after {i} attempts")
                    print(f"[debug] attack0.improve_signature_and_recover_bj: F2: M={M2} B={B2}")
                # ~ X2 = Xi
                break

        if M2 is None:
            if mode == 0:
                target_zone.add_blacklist(X0)
            continue

        if (M2[0]-M1[0]) == 0.0:
            if cfg.dbg_layer0:
                print("[debug] attack0.improve_signature_and_recover_bj: weird case of M1=M2")
            target_zone.add_blacklist(X0)
            continue

        new_signature = [ 1 ]
        for i in range(1,input_dimension):
            ai = convert_to_float64((M2[i]-M1[i])/(M2[0]-M1[0]))
            new_signature.append(ai)

        if cfg.dbg_layer0:
            print(f"[debug] attack0.improve_signature_and_recover_bj: found {new_signature}")

        # We now need to check that this signature is consistent.
        # This first test is the most satisfying but also the most
        # difficult to satisfy therefore it will only be useful when
        # the signature is too fuzzy.
        count = 0
        for i in range(input_dimension):
            if np.abs(new_signature[i]-original_signature[i]) < 1e-3:
                count += 1

        if count != input_dimension:
            norm_product = np.linalg.norm(original_signature) * np.linalg.norm(new_signature)
            dot_product = np.dot(original_signature, new_signature)
            similarity = dot_product / norm_product
            err = np.abs(np.abs(similarity))
            if np.abs(err) <= 0.999:
                if cfg.dbg_layer0:
                    print(f"\t-> Rejecting {new_signature} (err:{err})")
                if mode == 0:
                    target_zone.add_blacklist(X0)
                continue

        if count == input_dimension:
            print(f"\t-> Accepting {BRIGHT(new_signature[:4])}[...] with tol:{1e-3}")
        else:
            print(f"\t-> Accepting {BRIGHT(new_signature[:4])}[...] with (err:{err})")
        new_bj = convert_to_float64((B2-B1)/(M2[0]-M1[0]))
        if cfg.dbg_layer0:
            print(f"[debug] attack0.improve_signature_and_recover_bj: successfully found bij:{new_bj}")

        target_zone.set_neuron_signature(new_signature)
        target_zone.set_neuron_bj(new_bj)
        target_zone.set_classification(NLZONE_SIG_HOLDER)
        target_zone.patched=True
        return

    if cfg.dbg_layer0:
        print(f"[debug] attack0.improve_signature_and_recover_bj: failed to improve {original_signature}")
    return

def attack0_improve_signature_and_recover_bj(dnn_obj, target_zone, epsilon, radius=1, nr_attempts=256, coef=0.1, truncation=0, turbo=True):
    '''
    Just a wrapper...
    '''
    if turbo:
        # Avoid double patching :>
        if target_zone.patched:
            return
        current_seed = dnn_obj.get_seed()
        points = target_zone.get_points(reject_blacklisted=True)[:16]
        ret, result = booster.FastLZA(dnn_obj.c_dnn, target_zone.get_hyperplan_signature(), points, seed=current_seed, truncation=truncation, verbose=cfg.dbg_layer0)
        current_seed += 1337
        dnn_obj.set_seed(current_seed)
        if ret == 0:
            new_signature, new_bj = result
            target_zone.set_neuron_signature(new_signature)
            target_zone.set_neuron_bj(new_bj)
            target_zone.set_classification(NLZONE_SIG_HOLDER)
            target_zone.patched=True
            return
        else:
            for p in points:
                target_zone.add_blacklist(p)
    else:
        return __attack0_improve_signature_and_recover_bj_slow(dnn_obj, target_zone, epsilon, radius=radius, nr_attempts=nr_attempts, coef=coef)

def update_boundary(current_boundary, min_bound=4, max_bound=8192*16):
    current_boundary *= 4
    if current_boundary > max_bound:
        current_boundary = min_bound
    return current_boundary

def attack0_recover_signatures_hp(dnn_obj, epsilon, nr_attempts, boundary, candidate_threshold=8, nr_min_linear_zones=2, siever=None):
    """
    Attempt to recover the HP signatures of the layer0.
    This function relies on several things:
    - linear and non linear zones as detected by the siever
    - the whitelist/blacklist technique used to select the signatures belonging to the first layer.
    Note:
        a) This only works for contractive networks.
        b) The selection process will fail with sigmoid/tanh by definition.
    """

    assert dnn_obj.is_HP is True
    freezing = False
    # ~ stats = {}
    # ~ stats['timings'] = {}
    # ~ stats['timings']['sieving'] = 0
    # ~ stats['timings']['sig_fixing'] = 0
    # ~ stats['timings']['cheating'] = 0
    # ~ stats['timings']['db_update'] = 0
    # ~ stats['timings']['hyperplan_detection'] = 0
    # ~ stats['timings']['attack'] = 0
    tg1 = time.time()
    current_seed = dnn_obj.get_seed()

    # When attacking layer 0, the input dimension is the dimension of the DNN's input.
    input_dimension = dnn_obj.get_input_dimension()
    nr_neurons_layer0 = dnn_obj.get_nr_neurons(0) # Architecture is known by definition.

    # First we need to create these objects.
    linear_zones = LinearZones(dnn_obj,debug=cfg.dbg_lzones)
    nl_zones = NonLinearZones(dnn_obj=dnn_obj, debug=cfg.dbg_nlzones)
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
        current_lz_candidates = siever.get_linear_zones()
        linear_zones.append(current_lz_candidates)
        print(f"\t-> NL zones: {len(nl_zones)}")
        print(f"\t-> Linear zones: {len(linear_zones)}")

    # A first sieving should be done with bound=4096 to find enough linear zones
    i = 0
    while 1:

        if len(linear_zones) >= nr_min_linear_zones:
            break

        print(f"[+] Sieving signature candidates using {BRIGHT(256)} random points (boundary forced to 4096)")
        new_nl_zones_candidates, new_linear_zones_candidates = siever.run(256, 4096, epsilon)
        print(f"\t-> Found {BRIGHT(len(new_nl_zones_candidates))} new NL zones candidates and {BRIGHT(len(new_linear_zones_candidates))} new linear zones")

        nl_zones.append(new_nl_zones_candidates)
        nl_zones.update_classification()
        linear_zones.append(new_linear_zones_candidates)

        print(f"\t-> Current number of non linear zones: {BRIGHT(nl_zones.get_nr_zones())}")
        print(f"\t-> Current number of linear zones: {BRIGHT(len(linear_zones))}")
        i += 1

    # Performs a first filtering
    Keep, NoKeep = svd_detect_layerN_zones(nl_zones, linear_zones, input_dimension, nr_neurons_layer0, sum_threshold=256)

    # Second sieving with boundary being user controlled.
    accuracy_regression_linear = 2
    old_nr_current_candidates = 0
    old_nr_missing_signs = 0
    stagnation = 0
    while 1:

        current_candidates = nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
        nr_current_candidates = len(current_candidates)
        nr_missing_signs = nr_current_candidates - len(list(filter(lambda x: x.get_neuron_sign(), current_candidates)))
        layer0_nlzones = nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
        current_nr_layer0_signatures = len(layer0_nlzones)

        print(f"[+] Loop2, iteration:{i}")
        print(f"\t-> Current number of NL zones: {BRIGHT(len(nl_zones))}")
        print(f"\t-> Current number of linear zones: {BRIGHT(len(linear_zones))}")
        print(f"\t-> Current number of signatures in layer0: {BRIGHT(current_nr_layer0_signatures)}")
        print(f"\t-> Current number of missing signs in layer0 candidates: {BRIGHT(nr_missing_signs)} / {BRIGHT(nr_current_candidates)}")

        cheat_layer0_signature_recovery(dnn_obj, nl_zones)
        nl_zones.display(apply_color)
        # Currently not necessary, too much visual pollution.
        # ~ linear_zones.display()

        if current_nr_layer0_signatures == nr_neurons_layer0:
            print(f"[+] Found the {nr_neurons_layer0} signatures!")
            tg2 = time.time()
            # ~ stats['timings']['attack'] = (tg2-tg1)
            return 0, layer0_nlzones

        if current_nr_layer0_signatures > nr_neurons_layer0:
            print(f"[!] Found {nr_neurons_layer0} signatures which is more than required...")
            tg2 = time.time()
            # ~ stats['timings']['attack'] = (tg2-tg1)
            return 0, layer0_nlzones

        print(f"[+] Sieving signature candidates using {BRIGHT(nr_attempts)} random points and boundary={BRIGHT(boundary)}...")
        new_nl_zones_candidates, new_linear_zones_candidates = siever.run(nr_attempts, boundary, epsilon)
        print(f"\t-> Found {BRIGHT(len(new_nl_zones_candidates))} new good candidates and {BRIGHT(len(new_linear_zones_candidates))} new linear zones")

        linear_zones.append(new_linear_zones_candidates)
        # At this point if we already detected the full layer0, adding more
        # non linear zones can only hurt us.

        if not freezing:
            nl_zones.append(new_nl_zones_candidates)
        nl_zones.update_classification()
        svd_detect_layerN_zones(nl_zones, linear_zones, input_dimension, nr_neurons_layer0)

        if not svd_contains_full_layer0(nl_zones, linear_zones, nr_neurons_layer0, accuracy_regression_linear):
            print("[!] Not all the signatures have been detected yet!")

            if old_nr_current_candidates and nr_current_candidates and (old_nr_missing_signs/old_nr_current_candidates) >= (nr_missing_signs/nr_current_candidates):
                print("[!] Stagnation of results detected!")
                stagnation += 1
            else:
                stagnation = 0

            if stagnation > 1:
                print("[!] An action is required!")
                boundary = update_boundary(boundary)

            old_nr_missing_signs = nr_missing_signs
            old_nr_current_candidates = nr_current_candidates
            # Reseeding to perform a new sieving.
            current_seed += 1337
            dnn_obj.set_seed(current_seed)
            i+=1
            continue

        print("/!\\ All the signatures are now in the NL zones, let's identify them.")
        freezing = True # Prevent any further addition of NL zones in the layer0 candidates

        nr_new_l0_sigs = svd_detect_layer0_zones(nl_zones, linear_zones, nr_neurons_layer0, accuracy_regression_linear)
        if nr_new_l0_sigs == 0:
            print("[!] 0 new layer0 signature has been identified! Updating sieving parameters...")
            boundary = update_boundary(boundary)
            accuracy_regression_linear+=1
            # Too much accuracy would make it slow.
            if accuracy_regression_linear > 4:
                accuracy_regression_linear = 2
        else:
            print(f"\t-> {BRIGHT(nr_new_l0_sigs)} layer0 signature(s) have been identified!")

        i+=1

    tg2 = time.time()
    # ~ stats['timings']['attack'] = (tg2-tg1)
    return -1, []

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

def attack0_recover_signatures_lp(dnn_obj, epsilon, nr_attempts, boundary, candidate_threshold=2, truncate=0, turbo=False, siever=None, nr_iterations_max=1):
    """
    Attempt to recover the signatures of the layer0.
    This function relies on several things:
    - linear and non linear zones as detected by the siever
    - the whitelist/blacklist technique used to select the signatures belonging to the first layer.
    Note:
        a) This only works for contractive networks.
        b) The selection process will fail with sigmoid/tanh by definition.
    """

    dynamic_boundary = False
    if boundary == 0:
        dynamic_boundary = True
        # resets the value to 4096
        boundary = 4096

    assert dnn_obj.is_HP is False
    # ~ stats = {}
    # ~ stats['nr_nl_zones'] = 0
    # ~ stats['nr_layer0'] = 0
    # ~ stats['nr_layerN'] = 0
    # ~ stats['nr_candidates'] = 0
    # ~ stats['nr_sign_holders'] = 0

    # Architecture is known by definition.
    nr_neurons_layer0 = dnn_obj.get_nr_neurons(0)

    # First we need to create these objects.
    nl_zones = NonLinearZones(dnn_obj=dnn_obj, debug=cfg.dbg_nlzones)
    nl_zones.set_mindistance(5)
    nl_zones.set_truncation(truncate)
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
        print("\t-> Linear zones: (discarded in LP)")

    # To interrupt the process should it be required.
    if cfg.early_abort:
        print("[+] Signal handler enabled.")
        signal.signal(signal.SIGTERM, early_exit)
        # ~ signal.signal(signal.SIGKILL, early_exit)
        signal.signal(signal.SIGUSR1, early_exit)

    # Only effective on the 'slow/python' mode.
    siever.add_hyperplan_handler(hyperplan_handler, None)
    siever.set_ref_index(0)

    input_dimension = dnn_obj.get_input_dimension()
    # ~ boundary_stats = {}
    i = 0
    nr_nlzones_detected = 0
    while 1:

        layer0_nlzones = nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
        current_nr_layer0_signatures = len(layer0_nlzones)

        if gl_early_exit:
            cheat_layer0_signature_recovery(dnn_obj, nl_zones, fast_mode=False)
            return 0, layer0_nlzones

        print(f"[+] Loop2, iteration:{i}")
        print(f"\t-> Current number of NL zones: {BRIGHT(len(nl_zones))}")
        print(f"\t-> Current number of signatures in layer0: {BRIGHT(current_nr_layer0_signatures)}")
        i+=1
        if current_nr_layer0_signatures == nr_neurons_layer0:
            print(f"[+] Found the {nr_neurons_layer0} signatures!")
            nl_zones.display(apply_color, lower_threshold=NLZONE_FIRST)
            t1 = time.time()
            cheat_layer0_signature_recovery(dnn_obj, nl_zones, fast_mode=False)
            t2 = time.time()
            stats.layer0.time_cheating_display += (t2-t1)
            # ~ stats['nr_layer0'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)])
            # ~ stats['nr_layerN'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_OTHER_LAYER_SIG_HOLDER)])
            # ~ stats['nr_candidates'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_SIG_CANDIDATE)])
            # ~ stats['nr_sign_holders'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)])
            # ~ stats['nr_nl_zones'] = sum([zone.get_nr_points() for zone in nl_zones])
            return 0, layer0_nlzones

        if current_nr_layer0_signatures > nr_neurons_layer0:
            print(f"[!] Found {current_nr_layer0_signatures} signatures which is more than required...")
            nl_zones.display(apply_color, lower_threshold=NLZONE_FIRST)
            t1 = time.time()
            cheat_layer0_signature_recovery(dnn_obj, nl_zones, fast_mode=False)
            t2 = time.time()
            stats.layer0.time_cheating_display += (t2-t1)
            # ~ stats['nr_layer0'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)])
            # ~ stats['nr_layerN'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_OTHER_LAYER_SIG_HOLDER)])
            # ~ stats['nr_candidates'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_SIG_CANDIDATE)])
            # ~ stats['nr_sign_holders'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)])
            # ~ stats['nr_nl_zones'] = sum([zone.get_nr_points() for zone in nl_zones])
            return 0, layer0_nlzones

        print(f"[+] Sieving signature candidates using {BRIGHT(nr_attempts)} random points, boundary={BRIGHT(boundary)}, turbo:{BRIGHT(turbo)}")
        t1 = time.time()
        new_nl_zones_candidates, _ = siever.run(nr_attempts, boundary, epsilon, turbo=turbo, truncation=truncate)
        t2 = time.time()
        stats.layer0.time_siever += (t2-t1)

        current_seed  = dnn_obj.get_seed()
        current_seed += 1337
        dnn_obj.set_seed(current_seed)
        print(f"\t-> Found {BRIGHT(len(new_nl_zones_candidates))} new good candidates")
        nr_nlzones_detected += len(new_nl_zones_candidates)
        print(f"\t-> Total: {BRIGHT(nr_nlzones_detected)} candidates")
        # ~ if not boundary in boundary_stats.keys():
            # ~ boundary_stats[boundary] = [0, 0]
        # ~ boundary_stats[boundary][0] += 1
        # ~ boundary_stats[boundary][1] += len(new_nl_zones_candidates)

        print("[+] Updating the db ofcandidates with the results...")
        old_nr_candidates = len(nl_zones.get_zones_of_type(NLZONE_SIG_CANDIDATE))
        t1 = time.time()
        nl_zones.append(new_nl_zones_candidates)
        nl_zones.update_classification()
        t2 = time.time()
        stats.layer0.time_db_update += t2-t1

        current_candidates = nl_zones.get_zones_of_type(NLZONE_SIG_CANDIDATE)
        current_nr_candidates = len(current_candidates)
        print(f"\t-> db updated in {(t2-t1):.2f}s")
        print(f"\t-> Added {BRIGHT(current_nr_candidates-old_nr_candidates)} new candidate(s)")
        print(f"[+] Attempting to improve the {current_nr_candidates} signatures... (this _will_ take time)")
        current_candidates += nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
        t1 = time.time()
        for candidate_zone in current_candidates:
            if candidate_zone.patched:
                continue
            print(f"\t-> Working on {BRIGHT(candidate_zone.get_hyperplan_signature()[:4])}[...]")
            attack0_improve_signature_and_recover_bj(dnn_obj, candidate_zone, epsilon, truncation=truncate, turbo=turbo)
        t2 = time.time()
        stats.layer0.time_sig_fixup += (t2-t1)

        current_candidates = nl_zones.get_zones_of_type(NLZONE_SIG_CANDIDATE)
        new_nr_candidates = current_nr_candidates - len(current_candidates)
        print(f"\t-> success rate: {BRIGHT(new_nr_candidates)}/{BRIGHT(current_nr_candidates-old_nr_candidates)}")

        t1 = time.time()
        current_candidates = nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
        for candidate_zone in current_candidates:
            attack0_detect_layer0_hyperplans(dnn_obj, epsilon, candidate_zone)
            if candidate_zone.get_classification() == NLZONE_CURRENT_LAYER_SIG_HOLDER:
                print(f"[!] New layer0 hyperplan detected: {BRIGHT(candidate_zone.get_hyperplan_signature())}")
        t2 = time.time()
        stats.layer0.time_hyperplan_detection += (t2-t1)

        # This is required for external code such as FastSiever (cython w/ srand()).
        siever.display()
        if i == nr_iterations_max:
            nl_zones.display(apply_color, lower_threshold=NLZONE_FIRST)
            t1 = time.time()
            cheat_layer0_signature_recovery(dnn_obj, nl_zones, fast_mode=False)
            t2 = time.time()
            stats.layer0.time_cheating_display += (t2-t1)
            # ~ stats['nr_layer0'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)])
            # ~ stats['nr_layerN'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_OTHER_LAYER_SIG_HOLDER)])
            # ~ stats['nr_candidates'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_SIG_CANDIDATE)])
            # ~ stats['nr_sign_holders'] = sum([zone.get_nr_points() for zone in nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)])
            # ~ stats['nr_nl_zones'] = sum([zone.get_nr_points() for zone in nl_zones])
            return -1, layer0_nlzones

        nl_zones.display(apply_color)
        t1 = time.time()
        cheat_layer0_signature_recovery(dnn_obj, nl_zones, fast_mode=True)
        t2 = time.time()
        stats.layer0.time_cheating_display += (t2-t1)
        # Sieving all around.
        if dynamic_boundary:
            boundary = update_boundary(boundary)

        next_idx = np.random.randint(input_dimension)
        siever.set_ref_index(next_idx)

    return -1, layer0_nlzones

def attack0_recover_signatures(dnn_obj, epsilon, nr_attempts, boundary, truncate=0, turbo=False, siever=None):

    if dnn_obj.is_HP:
        return attack0_recover_signatures_hp(dnn_obj, epsilon, nr_attempts, boundary, candidate_threshold=8, nr_min_linear_zones=10, siever=siever)
    else:
        return attack0_recover_signatures_lp(dnn_obj, epsilon, nr_attempts, boundary, candidate_threshold=2, truncate=truncate, turbo=turbo, siever=siever, nr_iterations_max=256)
