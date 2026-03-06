#!/usr/bin/env python3

import sys
import os
import time
import signal
import itertools
import copy
# To shutdown some error messages
# - Does not work in Arch Linux and ProtoBuf still complains.
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import scipy

# Internal API.
sys.path.append(".")
from mstealer.libDNN import convert_to_float64, get_mat_layer_i
from mstealer.libDNN import get_signature_correlation, hamming_weight
sys.path.append("./mstealer/backend/booster")
from mstealer.nlzone import NonLinearZones
from mstealer.nlzone import NLZONE_SIG_HOLDER, NLZONE_FIRST
from mstealer.nlzone import NLZONE_OTHER_LAYER_SIG_HOLDER
from mstealer.nlzone import NLZONE_CURRENT_LAYER_SIG_HOLDER
from mstealer.nlzone import NLZONE_SIG_CANDIDATE
from mstealer.nlzone import hamming_distance
from mstealer.siever import Siever, extract_a0_from_v0v1
from mstealer.attack_a0 import attack_recover_a0v2, attack_recover_layer0_a0

# Configuration & display
from display import cheat_layerN_signature_recovery_peeloff
from display import cheat_layerN_signature_recovery_unmasking
from display import apply_color, BRIGHT
sys.path.append("./mstealer")
from mstealer.config import GlobalConfig
cfg = GlobalConfig()


gl_early_exit = False

def early_exit(signum, frame):
    global gl_early_exit
    print(f"[!] Signal {signum} received: end of the race!")
    gl_early_exit = True


########################################################################
# TODO: to refactor
########################################################################


def get_LMYi(dnn_obj, Xi, current_layer, non_linearity=True):
    L = []
    M = []
    X0 = Xi
    for layer_idx in range(current_layer):
        nr_neurons_at_li = len(dnn_obj.get_neurons(layer_idx))
        m = []
        X1 = []
        for neuron_id in range(nr_neurons_at_li):
            answer, r = dnn_obj.is_neuron_active_at_Xi2(layer_idx, neuron_id, X0) # TODO.
            m.append(int(answer))
            X1.append(r)
        L += m
        M.append(m)
        X0 = X1
    return X0, M, L



def build_mask_from_binarray(state):
    M = []
    neurons = []
    no_neurons = []
    for i in range(len(state)):
        L = [0]*len(state)
        if state[i]:
            L[i] = 1
            neurons.append(i)
        else:
            no_neurons.append(i)
        M.append(L)
    return np.array(M, dtype=np.float64), neurons, no_neurons

# Construire la matrice du layer.
def get_Mf(dnn_obj, current_layer, M):
    Mf = np.identity(dnn_obj.get_input_dimension())
    for li in range(current_layer):
        Mi, _, _ = get_mat_layer_i(dnn_obj, li)
        Ii, _, _ = build_mask_from_binarray(M[li])
        A = np.linalg.matmul(Ii,Mi.T)
        Mf = np.linalg.matmul(A,Mf)
    return Mf


###
# RECOMBINATION - Needs to be REWRITTEN ENTIRELY COMPLETELY DEPRECATED.
###

def reduce_coef(c,nbr_decimal=7):
    return int(c*(10**nbr_decimal))/(10**nbr_decimal)

def reduce_coef2(c,threshold=1e-15):
    if np.abs(c) < threshold:
        return 0
    else:
        return c

def reducer(n, b=1e-12):
    return int(n * b**-1)*b


class PartialSignature:

    def __init__(self, sig):
        self.sig = sig
        self.sig_reduced = list(map(reducer, sig))
        self.weights = list(filter(lambda x: x != 1.0 and x != 0.0, self.sig_reduced))
        self.support = list(map(lambda x: 1 if x else 0, sig))
        self.one_position = sig.index(1.0)
        assert sig.count(1.0) == 1

    def sorting_length(self):
        return len(self.weights)

    def get_one_position(self):
        return self.one_position

    def has_doublon(self):
        seen = []
        for elt in self:
            if not elt:
                continue
            if reducer(elt) in seen:
                return True
            seen.append(reducer(elt))
        return False

class Group:

    def __init__(self, one_position=0, siglen=4):
        self.weights = [ 0 ] * siglen
        self.elements = []
        self.one_position = one_position

    def add(self, element):
        weights = element.weights
        for w in weights:
            idx = element.sig_reduced.index(w)
            assert idx in range(len(self.weights))
            assert idx != self.one_position
            if not self.weights[idx] == 0 and not self.weights[idx] == w:
                if cfg.dbg_layerN:
                    print(f"WARNING, replacing {self.weights[idx]} with {w}")
            self.weights[idx] = w
        self.elements.append(element)

    def has_weight(self, weight):
        return weight in self.weights

    def export_signature(self):
        sig = copy.deepcopy(self.weights) # TODO: increase the precision
        sig[self.one_position] = 1
        return sig

class Groups:

    def __init__(self, siglen):
        self.siglen = siglen
        self.lists = [ [] for i in range(siglen) ]

    def quicksort(self, L):
        if len(L) <= 1:
            return L
        else:
            pivot = L[0]
            left = [x for x in L[1:] if x.sorting_length() < pivot.sorting_length()]
            right = [x for x in L[1:] if x.sorting_length() >= pivot.sorting_length()]
            return self.quicksort(left) + [pivot] + self.quicksort(right)

    def get_signatures(self, main_group_only=True):
        return [ g.export_signature() for g in self.lists[0] ]

    def add(self, partial_signatures):

        ps_objs = [ PartialSignature(ps) for ps in partial_signatures ]
        ps_objs_sorted = self.quicksort(ps_objs)
        while len(ps_objs_sorted):
            elt = ps_objs_sorted.pop()
            one_position = elt.get_one_position()
            current_list = self.lists[one_position]
            found = 0
            for group in current_list:
                for w in elt.weights:
                    if group.has_weight(w):
                        found=1
                        if cfg.dbg_layerN:
                            print("adding", elt.weights, "to", group)
                        group.add(elt)
                        break
                if found:
                    break
            if not found:
                if len(elt.weights) != 0:
                    group = Group(one_position, siglen=self.siglen)
                    group.add(elt)
                    current_list.append(group)

# TODO: Needs to be refactored...
class Buckets(list):

    def __init__(self, iterable=[], nr_neurons=4, input_dimension=4, candidate_threshold=2, nbr_decimal=4, debug=False):
        super().__init__(str(item) for item in iterable)
        self.candidate_threshold = candidate_threshold
        self.dnn_obj = None
        self.debug = debug
        self.coeffs = [ [] for _ in range(input_dimension) ]
        self.counter = 0
        self.nbr_decimal = nbr_decimal
        self.input_dimension = input_dimension
        for idx in range(input_dimension):
            self.coeffs[idx] = []
            for _ in range(input_dimension):
                self.coeffs[idx].append({})

    def append(self, elements):
        for element in elements:
            Xi, signature = element
            one_index = signature.index(1.0)
            if signature.count(1.0) != 1:
                continue
            super().append((Xi, signature))
            for i, coeff in enumerate(signature):
                c = reduce_coef(reduce_coef2(coeff), self.nbr_decimal)
                if not c in self.coeffs[one_index][i]:
                    self.coeffs[one_index][i][c] = []
                self.coeffs[one_index][i][c].append([ self.counter, signature ])
            self.counter+=1

    def get_dnn(self):
        return self.dnn_obj

    def set_dnn(self, dnn_obj):
        self.dnn_obj = dnn_obj

    def display(self):

        for lead_coef in range(self.input_dimension):
            tmp_list = []
            for i in range(len(self.coeffs[lead_coef])):
                tmp_dic = {}
                for k in self.coeffs[lead_coef][i].keys():
                    if k and len(self.coeffs[lead_coef][i][k]) >= self.candidate_threshold:
                        L = list(map(lambda x: x[0], self.coeffs[lead_coef][i][k]))
                        tmp_dic[k] = L
                tmp_list.append(tmp_dic)

            sig_partials = []
            indexes = []
            for i in range(self.input_dimension):
                if i == lead_coef:
                    continue
                indexes.append(i)

            combinaisons = itertools.combinations(range(self.input_dimension-1), 2)
            for i,j in list(combinaisons):
                c0 = tmp_list[indexes[i]]
                c1 = tmp_list[indexes[j]]
                for p in itertools.product(c0,c1):
                    intersection = list(set(c0[p[0]]) & set(c1[p[1]]))
                    if intersection:
                        sig_partial = [ 0 ] * self.input_dimension
                        sig_partial[lead_coef] = 1.0
                        sig_partial[indexes[i]] = p[0]
                        sig_partial[indexes[j]] = p[1]
                        sig_partials.append(sig_partial)

            if not sig_partials:
                return

            groups = Groups(self.input_dimension)
            groups.add(sig_partials)
            if cfg.dbg_layerN:
                for L in groups.lists:
                    print(f"GRP{lead_coef} -----------------", len(L))
                    for g in L:
                        print(f"GRP{lead_coef}", g.export_signature(), hamming_weight(g.export_signature()))

###
# Partial signature recovery API.
###





########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################


def compute_partial_neuron_signature(dnn_obj, target_zone, Xi, target_layer):

    hyperplan_signature = target_zone.get_hyperplan_signature()
    _, neuron_states, _ = get_LMYi(dnn_obj, Xi, target_layer, non_linearity=False)
    Mf = get_Mf(dnn_obj, target_layer, neuron_states)
    r = np.linalg.pinv(Mf.transpose()) @ hyperplan_signature
    partial_signature0 = r/r[0]
    partial_signature1 = list(map(lambda x: int(np.abs(x)>1e-13)*x, partial_signature0))
    if cfg.dbg_layerN:
        print("[debug] LEAK:", partial_signature1)
    return partial_signature1

def get_linear_function(dnn_obj, Xi, radius, inverse_function=None):

    def id_function1(x,y):
        return x

    if inverse_function is None:
        inverse_function = id_function1

    Fi = []
    input_dimension = dnn_obj.get_input_dimension()
    for i in range(input_dimension):

        epsEi = radius*dnn_obj.get_Ei(i,input_dimension)
        X1 = Xi
        X2 = Xi+epsEi

        if not dnn_obj.check_linearity(X1, epsEi):
            return None, None

        Y1 = dnn_obj.F(inverse_function(X1,X1))
        Y2 = dnn_obj.F(inverse_function(X2,X2))
        wi = (Y2-Y1)[0]
        Fi.append(convert_to_float64(wi/radius))

    s = 0.0
    for i in range(len(list(Xi))):
        s += list(Xi)[i]*Fi[i]
    Bi = dnn_obj.F(Xi)[0]-s

    return Fi, Bi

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

def attackN_improve_signature_from_peelingoff(dnn_obj, target_zone, starting_point, layer_id, epsilon, radius=1, nr_attempts=256, coef=0.1, create_invert_function=None):
    '''
    Improvement of the signature using the linear attack.
    '''

    if target_zone.patched:
        return

    input_dimension = dnn_obj.get_input_dimension()
    hyperplan_signature = target_zone.get_hyperplan_signature()
    if cfg.dbg_layerN:
        print(f"[debug] attackN.improve_signature: Working on {BRIGHT(hyperplan_signature)}")

    V = dnn_obj.create_point(list(hyperplan_signature))
    V /= V.norm()

    Ei = [ dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(i, input_dimension))) for i in range(input_dimension) ]

    M1 = None
    M2 = None

    # First step is to prepare a new set of points since the other points have no meaning in this layer.
    # The easiests method is probably to generate them randomly however since we do not have the bij for that specific
    # layer, we also need to check using the quotient attack that we are at the right place, ie within the NL zone of
    # our target. This does not give any guarantees but speeds things up considerably.
    points = [ starting_point ]
    for i in range(512):
        if len(points) >= 32:
            break
        Xi = dnn_obj.get_random_point_of_hyperplan2([hyperplan_signature,0], low_boundary=16, high_boundary=4096)
        ret, x = small_siever0(dnn_obj, Xi, Ei)
        is_found=False
        if ret == 2 and x[1] <= 1e-3 and np.allclose(x[0], hyperplan_signature[1], atol=1e-2):
            is_found=True
            points.append(Xi)

    # We can now start the sieving.
    for X0 in points:

        if cfg.dbg_layerN:
            print(f"[debug] attackN.improve_signature: sieving from {X0}")

        for i in range(nr_attempts):

            assert len(V) == len(X0)
            Xi = X0 - coef*i*V

            df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0])
            df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[1])

            if df3_x0 == 0 or df2_x0 == 0:
                M1, B1 = get_linear_function(dnn_obj, Xi, radius)
                if not M1:
                    continue
                _, neuron_activity1, _ = get_LMYi(dnn_obj, Xi, 1)
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: found a point in the linear area (1/2) after {i} attempts for F1")
                    print(f"[debug] attackN.improve_signature: F1: M={M1} B={B1}")
                # ~ X1 = Xi
                d1 = i
                break

            if (df2_x1/df2_x0) < 0:
                continue

            v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                M1, B1 = get_linear_function(dnn_obj, Xi, radius)
                if not M1:
                    continue
                _, neuron_activity1, _ = get_LMYi(dnn_obj, Xi, 1)
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: found a point in the linear area (2/2) after {i} attempts for F1")
                    print(f"[debug] attackN.improve_signature: F1: M={M1} B={B1}")
                # ~ X1 = Xi
                d1 = i
                break

            # ~ if cfg.dbg_layerN and i<32:
                # ~ print(f"[debug] attackN.improve_signature: v0[{i}]={v0b} (F1)")

        if M1 is None:
            continue

        for i in range(nr_attempts):

            Xi = X0 + i*coef*V

            df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0])
            df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[1])

            if df3_x0 == 0 or df2_x0 == 0:
                M2, B2 = get_linear_function(dnn_obj, Xi, radius)
                if not M2:
                    continue
                _, neuron_activity2, _ = get_LMYi(dnn_obj, Xi, 1)
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: found a point in the linear area (1/2) after {i} attempts for F2")
                    print(f"[debug] attackN.improve_signature: F2: M={M2} B={B2}")
                # ~ X2 = Xi
                d2 = i
                break

            if (df2_x1/df2_x0) < 0:
                continue

            v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                M2, B2 = get_linear_function(dnn_obj, Xi, radius)
                if not M2:
                    continue
                _, neuron_activity2, _ = get_LMYi(dnn_obj, Xi, 1)
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: found a point in the linear area (2/2) after {i} attempts for F2")
                    print(f"[debug] attackN.improve_signature: F2: M={M2} B={B2}")
                # ~ X2 = Xi
                d2 = i
                break

            # ~ if cfg.dbg_layerN and i<32:
                # ~ print(f"[debug] attackN.improve_signature: v0[{i}]={v0b} (F2)")

        if M2 is None:
            continue

        new_hyperplan_signature = [ 1.0 ]
        for i in range(1, input_dimension):
            if (M2[0]-M1[0]):
                ai = convert_to_float64((M2[i]-M1[i]) / (M2[0]-M1[0]))
            else:
                ai = convert_to_float64(0.0)
            new_hyperplan_signature.append(ai)

        if cfg.dbg_layerN:
            print(f"[debug] attackN.improve_signature: found {BRIGHT(new_hyperplan_signature)} as an attempt to replace {BRIGHT(hyperplan_signature)}")

        # We now need to check that this signature is consistent.
        count = 0
        for i in range(input_dimension):
            if np.abs(new_hyperplan_signature[i]-hyperplan_signature[i]) < 1e-3:
                count += 1

        if count != input_dimension:
            norm_product = np.linalg.norm(hyperplan_signature) * np.linalg.norm(new_hyperplan_signature)
            dot_product = np.dot(hyperplan_signature, new_hyperplan_signature)
            similarity = dot_product / norm_product
            err = np.abs(np.abs(similarity))
            if np.abs(err) <= 0.999:
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: rejecting {BRIGHT(new_hyperplan_signature)} with (err:{np.abs(err)})")
                continue

        hyperplan_bj = convert_to_float64((B2-B1)/(M2[0]-M1[0]))
        target_zone.set_hyperplan_signature(new_hyperplan_signature)
        target_zone.set_hyperplan_bj(hyperplan_bj)
        target_zone.set_points([X0])
        target_zone.patched=True
        if cfg.dbg_layerN:
            print(f"[debug] attackN.improve_signature: confirmed signature {BRIGHT(new_hyperplan_signature)} instead of {BRIGHT(hyperplan_signature)}")
            print(f"[debug] attackN.improve_signature: distance:({d1},{d2})")

        ####### TODO BUG: faire ca sur la totalité des layers precedents, pas juste sur 0.
        if neuron_activity1[0] != neuron_activity2[0]:
            if cfg.dbg_layerN:
                print(f"[debug] attackN.improve_signature: It probably is a layer-{0} hyperplan.")
            return

        # ~ print(neuron_activity1[1] == neuron_activity2[1])
        return

    if cfg.dbg_layerN:
        print(f"[debug] attackN.improve_signature: Failed to improve {BRIGHT(hyperplan_signature)}")
    return

def attackN_improve_signature_from_unmasking(dnn_obj, target_zone, layer_id, epsilon, radius=1, nr_attempts = 256, coef = 0.1, create_invert_function=None):
    '''
    Improvement of the signature using the linear attack.
    '''

    if target_zone.patched:
        return

    input_dimension = dnn_obj.get_input_dimension()
    hyperplan_signature = target_zone.get_hyperplan_signature()
    if cfg.dbg_layerN:
        print(f"[debug] attackN.improve_signature: Working on {BRIGHT(hyperplan_signature)}")

    V = dnn_obj.create_point(list(hyperplan_signature))
    V /= V.norm()

    Ei = [ dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(i, input_dimension))) for i in range(input_dimension) ]

    M1 = None
    M2 = None
    points = target_zone.get_points(reject_blacklisted=True)
    if len(points) == 0:
        points = [ dnn_obj.get_random_point_of_hyperplan2([hyperplan_signature,0], low_boundary=16, high_boundary=4096) for i in range(8) ]

    if points[0] is None:
        if cfg.dbg_layerN:
            print("[debug] attackN.improve_signature: troublesome signature, moving on for now.")
        return

    for X0 in points:

        invert_function1 = None

        for i in range(nr_attempts):

            # TODO: needs to be handled properly using missing linear transformations.
            assert len(V) == len(X0)
            Xi = X0 - coef*i*V

            df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0], inverse_function=invert_function1)
            df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[1], inverse_function=invert_function1)

            if df3_x0 == 0 or df2_x0 == 0:
                M1, B1 = get_linear_function(dnn_obj, Xi, radius, inverse_function=invert_function1)
                if not M1:
                    continue
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: found a point in the linear area (1/2) after {i} attempts")
                    print(f"[debug] attackN.improve_signature: F1: M={M1} B={B1}")
                _, neuron_activity1, _ = get_LMYi(dnn_obj, Xi, layer_id)
                # ~ X1 = Xi
                d1 = i
                break

            if (df2_x1/df2_x0) < 0:
                target_zone.add_blacklist(X0)
                continue

            v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                M1, B1 = get_linear_function(dnn_obj, Xi, radius, inverse_function=invert_function1)
                if not M1:
                    continue
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: found a point in the linear area (2/2) after {i} attempts")
                    print(f"[debug] attackN.improve_signature: F1: M={M1} B={B1}")
                _, neuron_activity1, _ = get_LMYi(dnn_obj, Xi, layer_id)
                # ~ X1 = Xi
                d1 = i
                break

        if M1 is None:
            target_zone.add_blacklist(X0)
            continue

        for i in range(nr_attempts):

            Xi = X0 + i*coef*V

            df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0], inverse_function=invert_function1)
            df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[1], inverse_function=invert_function1)

            if df3_x0 == 0 or df2_x0 == 0:
                M2, B2 = get_linear_function(dnn_obj, Xi, radius, inverse_function=invert_function1)
                if not M2:
                    continue
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: found a point in the linear area (1/2) after {i} attempts")
                    print(f"[debug] attackN.improve_signature: F2: M={M2} B={B2}")
                _, neuron_activity2, _ = get_LMYi(dnn_obj, Xi, layer_id)
                # ~ X2 = Xi
                d2 = i
                break

            if (df2_x1/df2_x0) < 0:
                target_zone.add_blacklist(X0)
                continue

            v0b = dnn_obj.cbrt(df3_x1/df3_x0)
            v1b = dnn_obj.sqrt(df2_x1/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                M2, B2 = get_linear_function(dnn_obj, Xi, radius, inverse_function=invert_function1)
                if not M2:
                    continue
                if cfg.dbg_layerN:
                    print(f"[debug] attackN.improve_signature: found a point in the linear area (2/2) after {i} attempts")
                    print(f"[debug] attackN.improve_signature: F2: M={M2} B={B2}")
                _, neuron_activity2, _ = get_LMYi(dnn_obj, Xi, layer_id)
                # ~ X2 = Xi
                d2 = i
                break

        if M2 is None:
            continue

        new_hyperplan_signature = [ 1.0 ]
        for i in range(1, input_dimension):
            if (M2[0]-M1[0]):
                ai = convert_to_float64((M2[i]-M1[i]) / (M2[0]-M1[0]))
            else:
                ai = convert_to_float64(0.0)
            new_hyperplan_signature.append(ai)

        if cfg.dbg_layerN:
            print(f"[debug] attackN.improve_signature: found {BRIGHT(new_hyperplan_signature)} as an attempt to replace {BRIGHT(hyperplan_signature)}")

        # We now need to check that this signature is consistent.
        count = 0
        for i in range(input_dimension):
            if np.abs(new_hyperplan_signature[i]-hyperplan_signature[i]) < 1e-4:
                count += 1

        if count != input_dimension:
            h_new = target_zone.compute_hash(new_hyperplan_signature)
            h_old = target_zone.get_hash()
            d = hamming_distance(h_old, h_new)
            corr = get_signature_correlation(hyperplan_signature, new_hyperplan_signature)
            if d != 0 or corr > 1e-4:
                if cfg.dbg_layer0:
                    print(f"\t-> Rejecting {BRIGHT(new_hyperplan_signature)} (d:{BRIGHT(d)}, corr:{corr:.4e})")
                target_zone.add_blacklist(X0)
                continue

            # ~ if cfg.dbg_layerN:
                # ~ print(f"[debug] attackN.improve_signature: rejecting {BRIGHT(new_hyperplan_signature)}")
            # ~ target_zone.add_blacklist(X0)
            # ~ continue

        if count == input_dimension:
            print(f"\t-> Accepting {BRIGHT(new_hyperplan_signature[:4])}[...] with tol:{1e-4}")
        else:
            print(f"\t-> Accepting {BRIGHT(new_hyperplan_signature[:4])}[...] with (d:{d} corr:{corr})")
        new_bj = convert_to_float64((B2-B1)/(M2[0]-M1[0]))
        if cfg.dbg_layer0:
            print(f"[debug] attack0.improve_signature_and_recover_bj: successfully found bij:{new_bj}")

        hyperplan_bj = convert_to_float64((B2-B1)/(M2[0]-M1[0]))
        target_zone.set_hyperplan_signature(new_hyperplan_signature)
        target_zone.set_hyperplan_bj(hyperplan_bj)
        target_zone.patched=True
        print(f"[debug] attackN.improve_signature: confirmed signature {BRIGHT(new_hyperplan_signature)} instead of {BRIGHT(hyperplan_signature)}")
        print(f"[debug] attackN.improve_signature: distance:({d1},{d2})")
        # ~ target_zone.set_ALZone1(M1,B1,X1,neuron_activity1)
        # ~ target_zone.set_ALZone2(M2,B2,X2,neuron_activity2)

        ####### TODO: faire ca sur la totalité des layers precedents, pas juste sur 0.
        if layer_id == 1 and neuron_activity1[0] != neuron_activity2[0]:
            if cfg.dbg_layerN:
                print(f"[debug] attackN.improve_signature: It probably is a layer{0} hyperplan.")
            target_zone.patched=True
            return

        attack_recover_a0v2(dnn_obj, [target_zone], epsilon, 1, target_coef=1)
        return

    if cfg.dbg_layerN:
        print(f"[debug] attackN.improve_signature: Failed to improve {BRIGHT(hyperplan_signature)}")
    return


######### Recover bi for layer1 (confirmé fonctionnel, a foutre au bon endroit.
'''
Mat0, B0, _ = get_mat_layer_i(dnn_obj, 0)
sigs_layer1 = dnn_obj.get_signatures(1, False)
Mat1 = list(map(lambda x: x[0], sigs_layer1))
n1_idx = N1.index(1)
n1x = Mat1[n1_idx]

########## TODO: Xi,Xi+epsilon & F() directement: plus precis?
D0 = 0
D1 = 0
val0 = [ 0.0 ] * len(neuron_activity1[0])
val0[0] = 1e-7 # whatever?
val1 = [ 0.0 ] * len(neuron_activity1[0])
val1[1] = 1e-7 # whatever?

Fi = []
for i in range(input_dimension):
    Fi.append(M2[i]-M1[i])

for i in range(len(neuron_activity1[0])):
    if neuron_activity1[0][i]:
        n0_idx = i
        D0 += n1x[n0_idx]*(np.dot(Mat0.transpose()[n0_idx],val0)+B0[n0_idx])
        D1 += n1x[n0_idx]*(np.dot(Mat0.transpose()[n0_idx],val1)+B0[n0_idx])

Cx2 = np.dot(Fi,val0)+(B2-B1)[0]
Cx3 = np.dot(Fi,val1)+(B2-B1)[0]
Q=Cx2/Cx3
BB = (Q*D1-D0)/(1-Q)
target_zone.set_neuron_bj(BB)
print(f"[debug] recover_bij: found neuron's bij: {BB}")

# CHEAT
############################################################
B1_target = list(map(lambda x: x[1], sigs_layer1))
print(f"CHEAT CHEAT B1 recovered: {BB} with err:{BB-B1_target[n1_idx]} (TODO)")
############################################################
'''


'''
def create_invert_function(dnn_obj, Xi0, current_layer=1):

    _, M, _ = get_LMYi(dnn_obj, Xi0, current_layer)
    # ~ print("M", M)

    # CONSTRUCTION DE MF/BF
    Mf = get_Mf(dnn_obj, Xi0, current_layer, M)

    def invert_function(Yi, Y0):
        if list(Yi) == list(Y0):
            return Xi0
        Epsilon = Yi-Y0
        preimage_Epsilon = np.linalg.pinv(Mf.T, rcond=1e-15) @ (np.array(Epsilon))
        return dnn_obj.create_point(list(np.array(list(Xi0)) + preimage_Epsilon))

    return 0, Xi0, invert_function
'''


###
# Method #1: LayerN signature recovery (N>1) by peeling-off
###

def get_neurons_activity_up_to_current_layer(dnn_obj, Xi, current_layer, non_linearity=True):
    L = []
    M = []
    X0 = Xi
    for layer_idx in range(current_layer):
        nr_neurons_at_li = len(dnn_obj.get_neurons(layer_idx))
        m = []
        X1 = []
        for neuron_id in range(nr_neurons_at_li):
            answer, r = dnn_obj.is_neuron_active_at_Xi2(layer_idx, neuron_id, X0) # TODO.
            m.append(int(answer))
            X1.append(r)
        L += m
        M.append(m)
        X0 = X1
    return X0, M, L

def peeloff_handler(Xi0, additional_params=None):

    assert additional_params and len(additional_params) ==3

    ref_index = 0 # Todo
    dnn_obj, boundary, current_layer = additional_params
    input_dim_network = len(Xi0)
    input_dim_curr_layer = dnn_obj.get_layer_i_dimension(current_layer)

    t1 = time.time()
    for i in range(256):

        # ~ tactivity1 = time.time()
        real_Yi0, real_Mi, _ = get_neurons_activity_up_to_current_layer(dnn_obj, Xi0, current_layer, non_linearity=True)
        # ~ tactivity2 = time.time()
        # ~ print("get_neurons_activity_up_to_current_layer:%.4f" % (tactivity2-tactivity1))

        # ~ tmf1 = time.time()
        Mf = get_Mf(dnn_obj, current_layer, real_Mi)
        # ~ tmf2 = time.time()
        # ~ print("get_Mf:%.4f" % (tmf2-tmf1))

        # Function to check if v is within Im(Mf) using the pseudo-inverse
        def is_in_col_pinv(v, Mf, tol=1e-12):
            x = np.linalg.pinv(Mf) @ (v)
            return np.linalg.norm(Mf @ x - v) < tol

        canonical_vectors = 0.1*np.eye(input_dim_curr_layer)
        reachable_indices = [i for i, e in enumerate(canonical_vectors) if is_in_col_pinv(e, Mf)]
        if len(reachable_indices) < 3 or reachable_indices[0] != 0: # To be patched (ref_index)
            # If we do not have enough vectors the signature wont hold enough information: waste of time.
            if cfg.dbg_layerN:
                print(f"[debug] peeloff_handler: candidate {i} is rejected (not enough vectors: {len(reachable_indices)})")
            Xi0 = dnn_obj.get_random_point(input_dim_network, B=boundary)
            continue

        def ei_subset_function():
            ei_indexes = list(filter(lambda x: x != ref_index, reachable_indices))
            return ei_indexes

        def invert_function(Yi, Y0, with_numpy=False, whitelist=False):

            if whitelist:
                return reachable_indices

            if list(Yi) == list(Y0):
                return Xi0
            kEpsilon = Yi-Y0

            # We observed that scipy's implementation was more accurate,
            # allowing us to have a very precise epsilon in the derivate.
            # From https://stackoverflow.com/questions/45391733/what-is-the-different-from-pythonnumpy-linalg-pinv-and-scipy-linalg-pinv-or-sci:
            # - scipy.linalg.pinv: Compute the (Moore-Penrose) pseudo-inverse
            # of a matrix. Calculate a generalized inverse of a matrix using
            # a least-squares solver.
            # - numpy.linalg.pinv: Calculate the generalized inverse of a
            # matrix using its singular-value decomposition (SVD) and including
            # all large singular values.

            if with_numpy:
                preimage_Epsilon = np.linalg.pinv(Mf, rcond=1e-14) @ ((np.array(kEpsilon)))
            else:
                preimage_Epsilon = scipy.linalg.pinv(Mf) @ (kEpsilon)

            P = np.array(list(Xi0)) + preimage_Epsilon
            return dnn_obj.create_point(P)

        # ~ tlast1 = time.time()
        sim_Yi0 = np.matmul(Mf,Xi0)
        Bf = (real_Yi0-sim_Yi0)
        fail=False
        for k in reachable_indices:
            Xi1 = Xi0 + 0.07*dnn_obj.get_Ei(k, len(Xi0))
            real_Yi1, _, _ = get_neurons_activity_up_to_current_layer(dnn_obj, Xi1, current_layer, non_linearity=True)
            sim_Yi1 = np.matmul(Mf,Xi1)
            err = np.array((sim_Yi1+Bf)-real_Yi1)
            rms = np.sqrt(np.mean(err**2))
            if rms > 1e-9:
                fail=True
                break

            x = scipy.linalg.pinv(Mf) @ (real_Yi1-Bf)
            alt_Yi1 = np.matmul(Mf,x)+Bf
            err = np.array(alt_Yi1-real_Yi1)
            rms = np.sqrt(np.mean(err**2))
        # ~ tlast2 = time.time()
        # ~ print("TLAST", tlast2-tlast1)

        if fail:
            if cfg.dbg_layerN:
                print(f"[debug] peeloff_handler: candidate {i} is rejected (precision issue)")
            Xi0 = dnn_obj.get_random_point(input_dim_network, B=boundary)
            continue

        t2 = time.time()
        if cfg.dbg_layerN:
                print(f"[debug] peeloff_handler: candidate {i} is accepted (in {t2-t1:.2f}s)")
        return 0, Xi0, invert_function, ei_subset_function

    return -1, None, None, None

def hyperplan_handler(hyperplan_signature, additional_params=None):
    '''
    A specific hyperplan handler that reduces the precision of the hyperplan's
    coefficients. Doing that allow to collide faster.
    '''
    def reduce_coef1(c,nbr_decimal=12):
        return int(c*(10**nbr_decimal))/(10**nbr_decimal)

    def reduce_coef2(c,threshold=1e-12):
        if np.abs(c) < threshold:
            return 0
        else:
            return c

    new_hyperplan_signature1 = [ reduce_coef1(hyperplan_signature[i], nbr_decimal=5) for i in range(len(hyperplan_signature)) ]
    hyperplan_signature = new_hyperplan_signature1
    new_hyperplan_signature2 = [ reduce_coef2(hyperplan_signature[i]) for i in range(len(hyperplan_signature)) ]
    hyperplan_signature = new_hyperplan_signature2
    return hyperplan_signature

def attackN_recover_signatures_peeloff(dnn_obj, layer_id, epsilon, nr_attempts, boundary, candidate_threshold=2, siever=None):
    '''
    Find the layer N signatures (N>0)
    Retrieves the layer N (=layer_id) signatures by sieving, peeling off
    the previous layers.
    '''

    alpha0 = 1e-2

    nl_zones = NonLinearZones(dnn_obj=dnn_obj, debug=cfg.dbg_nlzones, layer_id=layer_id, pseudo_collision=True)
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

    # To interrupt the process should it be required.
    if cfg.early_abort:
        print("[+] Signal handler enabled.")
        signal.signal(signal.SIGTERM, early_exit)
        # ~ signal.signal(signal.SIGKILL, early_exit)
        signal.signal(signal.SIGUSR1, early_exit)

    if not dnn_obj.is_HP:
        siever.add_hyperplan_handler(hyperplan_handler, None)

    # ~ nr_neurons_current_layer = dnn_obj.get_nr_neurons(layer_id)
    # ~ buckets = Buckets([], nr_neurons=nr_neurons_current_layer)
    # ~ buckets.set_dnn(dnn_obj)

    # Prepare the siever.
    siever.add_peeloff_handler(peeloff_handler, additional_params=(dnn_obj, boundary, layer_id))
    siever.set_ref_index(0)

    input_dimension = dnn_obj.get_input_dimension()
    Ei = [ dnn_obj.create_point(list(epsilon*dnn_obj.get_Ei(i, input_dimension))) for i in range(input_dimension) ]
    nr_max_iterations = 256
    i = 0
    while 1:

        if gl_early_exit:
            cheat_layerN_signature_recovery_peeloff(dnn_obj, nl_zones, layer_id)
            return 0, None, None

        print(f"[+] Sieving signature candidates using {BRIGHT(nr_attempts)} random points with boundary:{BRIGHT(boundary)})")
        t1 = time.time()
        new_nl_zones_candidates, _ = siever.run(nr_attempts, boundary, epsilon, alpha0=alpha0)
        t2 = time.time()
        print(f"\t-> Found {BRIGHT(len(new_nl_zones_candidates))} new NL zones candidates in {(t2-t1):.2f}s")
        print("[+] Updating classification...")
        nl_zones.append(new_nl_zones_candidates)
        nl_zones.update_classification()

        print("[+] Attempting to recover the full signatures...")
        saved_Xi = None
        partial_signatures = []
        current_candidates  = nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
        for candidate_zone in current_candidates:
            old_signature = candidate_zone.get_hyperplan_signature()
            if cfg.dbg_layerN:
                print(f"[debug] attackN.peeloff: current hyperplan/neuron signature:{BRIGHT(old_signature)}")
            points = candidate_zone.get_points(reject_blacklisted=True)
            hyperplan_found = False
            for Xi in points:

                hyperplan_signature = [ 1 ]
                for idx in range(1,input_dimension):

                    df1_x0, df2_x0, df3_x0, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[0], inverse_function=None)
                    df1_x1, df2_x1, df3_x1, _ = dnn_obj.compute_differentials_order_1234(Xi, Ei[idx], inverse_function=None)

                    if df3_x0 == 0 or df2_x0 == 0:
                        continue

                    if (df2_x1/df2_x0) < 0:
                        continue

                    v0b = dnn_obj.cbrt(df3_x1/df3_x0)
                    v1b = dnn_obj.sqrt(df2_x1/df2_x0)

                    if v0b == 1.0 or v1b == 1.0:
                        continue

                    delta = np.abs(np.abs(v0b)-np.abs(v1b))
                    if not delta < alpha0:
                        continue
                    a1 = extract_a0_from_v0v1(v0b,v1b)
                    hyperplan_signature.append(a1)

                if len(hyperplan_signature) == len(Xi):
                    hyperplan_found = True
                    saved_Xi = Xi
                    # ~ print("success")
                    break
                else:
                    # ~ print("failure")
                    candidate_zone.add_blacklist(Xi)

            if not hyperplan_found:
                if cfg.dbg_layerN:
                    print("[debug] attackN.peeloff: Could not find the original hyperplan")
                continue

            if cfg.dbg_layerN:
                print(f"[debug] attackN.peeloff: Computed the following hyperplan: {BRIGHT(hyperplan_signature)}")
            candidate_zone.set_hyperplan_signature(hyperplan_signature)

            attackN_improve_signature_from_peelingoff(dnn_obj, candidate_zone, Xi, layer_id, epsilon, create_invert_function=None)
            if not candidate_zone.patched:
                candidate_zone.add_blacklist(Xi)
                if cfg.dbg_layerN:
                    print("[debug] attackN.peeloff: Could not fix the hyperplan (2/2)")
                candidate_zone.set_hyperplan_signature(old_signature)
                continue

            if not candidate_zone.get_neuron_signature() and candidate_zone.patched:
                partial_signature = compute_partial_neuron_signature(dnn_obj, candidate_zone, saved_Xi, layer_id)
                if partial_signature:
                    print(f"\t-> New partial signature {BRIGHT(partial_signature)}")
                    if sum(partial_signature) == 1:
                        candidate_zone.set_classification(NLZONE_OTHER_LAYER_SIG_HOLDER)
                    elif partial_signature.count(0.0) != 0:
                        candidate_zone.set_classification(NLZONE_CURRENT_LAYER_SIG_HOLDER)
                        partial_signatures.append([Xi,partial_signature])
                    candidate_zone.set_neuron_signature(partial_signature)

        cheat_layerN_signature_recovery_peeloff(dnn_obj, nl_zones, layer_id)
        if cfg.dbg_layerN:
            nl_zones.display(apply_color, lower_threshold=NLZONE_FIRST)
        else:
            nl_zones.display(apply_color, lower_threshold=NLZONE_SIG_CANDIDATE)

        # ~ buckets.append(partial_signatures)
        # ~ buckets.display()

        i+=1
        if i > nr_max_iterations:
            break

    return 0, None, None

###
# Method #2: LayerN signature recovery (N>1) using signature recovery.
# Note: This is slower because statistically, these hyperplans occur much
# less often than the others.
###

def attackN_recover_signatures_unmasking(dnn_obj, layer_id, epsilon, nr_attempts, boundary, candidate_threshold=2, siever=None):
    '''
    Find the layer N signatures (N>0)
    Retrieves the layer N (=layer_id) signatures by sieving, this time we
    we do not mess with the sieving however 
    '''

    nl_zones = NonLinearZones(dnn_obj=dnn_obj, debug=cfg.dbg_nlzones, layer_id=layer_id)
    nl_zones.set_dnn(dnn_obj)
    nl_zones.set_candidate_threshold(candidate_threshold)

    if not siever:
        print("[+] Creating a new Siever object")
        siever = Siever(dnn_obj)
    else:
        print(f"[+] Using {BRIGHT(siever.name)} database")
        current_nlz_candidates = siever.get_nl_zones()
        nl_zones.append(current_nlz_candidates)
        nl_zones.update_classification()
        print(f"\t-> NL zones: {BRIGHT(len(nl_zones))}")
        cheat_layerN_signature_recovery_unmasking(dnn_obj, nl_zones)

    if not dnn_obj.is_HP:
        siever.add_hyperplan_handler(hyperplan_handler, None)

    nr_neurons_current_layer = dnn_obj.get_nr_neurons(layer_id)
    input_dimension = dnn_obj.get_input_dimension()
    buckets = Buckets([], nr_neurons=nr_neurons_current_layer, input_dimension=input_dimension, candidate_threshold=1)
    buckets.set_dnn(dnn_obj)

    nr_max_iterations = 256
    i = 0
    while 1:

        print(f"[+] Sieving signature candidates using {BRIGHT(nr_attempts)} random points with boundary:{BRIGHT(boundary)}")
        t1 = time.time()
        new_nl_zones_candidates, _ = siever.run(nr_attempts, boundary, epsilon)
        t2 = time.time()
        print(f"\t-> Found {BRIGHT(len(new_nl_zones_candidates))} new NL zones candidates in {t2-t1:.2f}s")
        nl_zones.append(new_nl_zones_candidates)
        nl_zones.update_classification()

        cheat_layerN_signature_recovery_unmasking(dnn_obj, nl_zones)
        nl_zones.display(apply_color)

        layerN_zone_candidates = nl_zones.get_zones_of_type(NLZONE_SIG_HOLDER)
        new_candidates = []
        for candidate_zone in layerN_zone_candidates:

            ################################
            attackN_improve_signature_from_unmasking(dnn_obj, candidate_zone, layer_id, epsilon, create_invert_function=None) #### TODO.
            ################################

            # We only compute partial signatues _after_ having improved the signature of the hyperplan.
            # Otherwise we will be in pain because the reversed coefficients will be too fuzzy and it
            # is going to be complicated to merge the partial signatures.
            if not candidate_zone.get_neuron_signature() and candidate_zone.patched:
                partial_signature = compute_partial_neuron_signature(dnn_obj, candidate_zone, candidate_zone.get_points()[0], layer_id)
                if partial_signature:
                    print(f"[debug] attackN_recover_signatures: new partial signature {BRIGHT(partial_signature)}")
                    candidate_zone.set_neuron_signature(partial_signature)
                    if sum(partial_signature) == 1:
                        candidate_zone.set_classification(NLZONE_OTHER_LAYER_SIG_HOLDER)
                    elif partial_signature.count(0.0) != 0:
                        candidate_zone.set_classification(NLZONE_CURRENT_LAYER_SIG_HOLDER)
                    # ~ Xi = candidate_zone.get_points()[0]
                    # ~ new_candidates.append([Xi,partial_mask])

        # ~ buckets.append(new_candidates)
        # ~ if new_candidates:
            # ~ buckets.display()

        # ~ boundary *= 4
        # ~ if boundary > 8192*16:
            # ~ boundary = 4

        i+=1
        if i > nr_max_iterations:
            break

    return None, None, None
