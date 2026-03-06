#!/usr/bin/env python3

import sys
from colorama import Fore
import numpy as np
import statistics

sys.path.append(".")
from libDNN import convert_to_float64
sys.path.append("./mstealer")
from mstealer.config import GlobalConfig
cfg = GlobalConfig()

###
# Support class
###

NLZONE_FIRST                    = 0
NLZONE_UNCLASSIFIED             = 0
NLZONE_SIG_CANDIDATE            = 1
NLZONE_SIG_HOLDER               = 2
NLZONE_CURRENT_LAYER_SIG_HOLDER = 3
NLZONE_OTHER_LAYER_SIG_HOLDER   = 4
NLZONE_LAST                     = 4

d_nlzone_classification = {
    NLZONE_UNCLASSIFIED:             "unclassified",         # Initial stage. It's probably a wrong signature until proven otherwise.
    NLZONE_SIG_CANDIDATE:            "signature-candidate",  # The zone potentially contains a set of (possibly truncated) signatures.
    NLZONE_SIG_HOLDER:               "signature-holder",     # The zone contains a full signature however we do not know yet if this comes from our target layer or not.
    NLZONE_CURRENT_LAYER_SIG_HOLDER: "current-layer",        # Definitely confirmed to hold a signature from the target layer
    NLZONE_OTHER_LAYER_SIG_HOLDER:   "other-layer"           # Definitely confirmed to hold a signature from a layer that is _not_ the target layer
}

d_nlzone_color_classification = {
    NLZONE_UNCLASSIFIED:             Fore.CYAN,    # Unknown (initial) state.
    NLZONE_SIG_CANDIDATE:            Fore.YELLOW,  # Potentially contains a signature.
    NLZONE_SIG_HOLDER:               Fore.BLUE,    # Contains a signature however we do not know if this comes from layer0 or not.
    NLZONE_CURRENT_LAYER_SIG_HOLDER: Fore.GREEN,   # Definitely confirmed to be a layer0 signature.
    NLZONE_OTHER_LAYER_SIG_HOLDER:   Fore.RED,     # Definitely confirmed to be a layer1+ signature.
}

def hamming_distance(sig1, sig2):
    """
    Hamming distance between 2 signatures
    """
    x = sig1 ^ sig2  # XOR
    return bin(x).count("1")

class NonLinearZone(list):

    def __init__(self, iterable=[], classification=NLZONE_UNCLASSIFIED, candidate_threshold=2, layer_id=0, pseudo_collision=False, debug=False, proj_mat=None):
        super().__init__(str(item) for item in iterable)
        self.classification = classification
        self.candidate_threshold = candidate_threshold
        self.debug = debug
        self.layer_id = layer_id
        self.pseudo_collision = pseudo_collision
        #------- NEW ---------
        self.patched = False # Hack for LP
        self.all_hashes = {}
        self.tmp_hash = None
        self.tmp_hyperplan_signature = None
        self.proj_mat = proj_mat
        self.is_truncated = False
        #------- NEW ---------
        # neuron parameters
        self.neuron_signature = None
        self.neuron_sign = 0
        self.neuron_bj = None
        self.neuron_a0 = None
        # signatures parameters
        self.hyperplan_signature = None
        self.hyperplan_bj = None
        # Important information to store!
        self.Xis = [] # The points of the colliding signatures
        self.sign_list = []
        self.blacklist = []
        # layer N specific
        self.partial_mask = None
        self.layern_blacklisted = False
        # Adjacent Linear Zones
        self.F1 = None
        self.X1 = None
        self.state1 = None
        self.F2 = None
        self.X2 = None
        self.state2 = None

    def set_ALZone1(self, M1, B1, X1, state1):
        self.F1 = [M1,B1]
        self.X1 = X1
        self.d1 = state1

    def set_ALZone2(self, M2, B2, X2, state2):
        self.F2 = [M2,B2]
        self.X2 = X2
        self.state2 = state2

    def get_F1(self):
        return self.F1

    def get_F2(self):
        return self.F2

    def get_X1(self):
        return self.X1

    def get_X2(self):
        return self.X2

    def append(self, candidate):
        '''
        Adding the candidate in the zone:
        Xi, Signature = candidate
        '''

        super().append(candidate)
        # ~ assert candidate[0] not in self.Xis
        self.Xis.append(candidate[0])
        if self.debug:
            print(f"[debug] nl_zone.append: adding new signature {candidate[1]} to the pool.")

        new_hash = self.compute_hash(candidate[1])
        if new_hash not in self.all_hashes.keys():
            self.all_hashes[new_hash] = []
        converted_sig = [convert_to_float64(candidate[1][i]) for i in range(len(candidate[1]))]
        if self.get_classification() < NLZONE_SIG_HOLDER and not self.is_truncated:
            for previous_sig in self.all_hashes[new_hash]:
                if previous_sig == converted_sig:
                    if self.debug:
                        print("[debug] nl_zone.append: signature collision detected!")
                        print("[debug] nl_zone.append: upgrading to SIG_HOLDER!")
                    self.set_classification(NLZONE_SIG_HOLDER)
                    self.set_hyperplan_signature(converted_sig)

            if self.pseudo_collision:
                if self.debug:
                    print("[debug] nl_zone.append: signature collision detected!")
                    print("[debug] nl_zone.append: upgrading to SIG_HOLDER!")
                self.set_classification(NLZONE_SIG_HOLDER)
                self.set_hyperplan_signature(converted_sig)

        self.all_hashes[new_hash].append(converted_sig)
        if self.debug:
            print("[debug] nl_zone.append: adding new hash")

        if self.classification <= NLZONE_SIG_CANDIDATE:
            old_sig = self.get_hyperplan_signature()
            self.update_tmp_hyperplan_signature()
            new_sig = self.get_hyperplan_signature()
            if old_sig != new_sig and self.debug:
                print(f"[debug] nl_zone.append: signature update: {old_sig} -> {new_sig}")

    # ~ def find_best_hash(self, signature):

    def compute_hash(self, alt_sig=None):
        '''
        Returns the hash of the zone.
        '''
        assert(self.proj_mat is not None)
        if alt_sig is not None:
            x = np.asarray(alt_sig)
        else:
            x = np.asarray(self.get_hyperplan_signature())
        proj = self.proj_mat.dot(x)          # projection aléatoire
        bits = (proj >= 0).astype(np.uint8)  # signe -> 0/1
        signature = 0
        for b in bits:
            signature = (signature << 1) | int(b)
        return signature

    def get_hash(self):
        if not self.tmp_hash:
            self.tmp_hash = self.compute_hash()
        return self.tmp_hash


    ###
    # Getters / Setters
    ###

    def enable_debug(self):
        self.debug = True

    def disable_debug(self):
        self.debug = False

    def get_candidate_threshold(self):
        return self.candidate_threshold

    def set_candidate_threshold(self, threshold):
        self.candidate_threshold = threshold

    ###
    # Access to the original raw data.
    # Note: signature is the signature of the hyperplan.
    ###

    def get_candidate_Xi(self, candidate_idx=0):
        return self[candidate_idx][0]

    def get_candidate_signatures(self):
        return [ x[1] for x in self ]

    def get_candidate_signature(self, candidate_idx=0):
        return self[candidate_idx][1]

    ###
    # Points
    ###

    def get_points(self, reject_blacklisted=False):
        if not reject_blacklisted:
            return self.Xis
        else:
            tmp_points = self.Xis
            return list(filter(lambda x: not self.is_blacklisted(x), tmp_points))

    def set_points(self, Xi_list):
        self.Xis = Xi_list

    def get_nr_points(self):
        return len(self.Xis)

    def add_blacklist(self, Xi):
        self.blacklist.append(Xi)

    def is_blacklisted(self, Xi):
        for pt in self.blacklist:
            # Should cover both cases: np.array/list
            if list(pt) == list(Xi):
                return True
        return False

    ###
    # Hyperplan - only 2 parameters (fow now: signature & bij)
    ###


    def get_tmp_hyperplan_signature(self):

        if self.tmp_hyperplan_signature:
            return self.tmp_hyperplan_signature
        self.update_tmp_hyperplan_signature()
        assert self.tmp_hyperplan_signature is not None
        return self.tmp_hyperplan_signature

    def update_tmp_hyperplan_signature(self):
        L = [ ]
        list_of_sigs_per_hash = list(self.all_hashes.values())
        for i, h in enumerate(self.all_hashes.keys()):
            for j in range(len(list_of_sigs_per_hash[i])):
                L.append(h)
        best_hash = statistics.mode(L)
        self.tmp_hash = best_hash
        # Favor the last element added in the list to add some dynamism
        self.tmp_hyperplan_signature = self.all_hashes[best_hash][-1]

    def get_hyperplan_signature(self):

        if self.get_classification() >= NLZONE_SIG_HOLDER:
            return self.hyperplan_signature

        # There won't be a stabilized signature for lower class nl_zones.
        # So let's just try to be clever here:
        return self.get_tmp_hyperplan_signature()

    def set_hyperplan_signature(self, signature):
        self.hyperplan_signature = signature

    def get_hyperplan_bj(self):
        return self.hyperplan_bj

    def set_hyperplan_bj(self, bj):
        self.hyperplan_bj = bj

    ###
    # Neuron - sig / bj / a0 / sign (SVD only)
    ###

    def get_neuron_signature(self):
        if self.layer_id == 0:
            return self.get_hyperplan_signature()
        else:
            return self.neuron_signature

    def set_neuron_signature(self, signature):
        if self.layer_id == 0:
            self.set_hyperplan_signature(signature)
        else:
            self.neuron_signature = signature

    def get_neuron_bj(self):
        if self.layer_id == 0:
            return self.get_hyperplan_bj()
        else:
            return self.neuron_bj

    def set_neuron_bj(self, bj):
        if self.layer_id == 0:
            self.set_hyperplan_bj(bj)
        else:
            self.neuron_bj = bj

    def get_neuron_sign(self):
        return self.neuron_sign

    def set_neuron_sign(self, s):
        self.neuron_sign = s

    def get_neuron_a0(self):
        return self.neuron_a0

    def set_neuron_a0(self, a0):
        self.neuron_a0 = a0

    def set_sign_into_list(self, s):
        self.sign_list.append(s)

    ###
    # Classification specific API.
    ###

    def get_classification(self, as_str=False):
        if as_str:
            return d_nlzone_classification[self.classification]
        else:
            return self.classification

    def set_classification(self, new_class):
        self.classification = new_class

    def get_classification_color(self):
            return d_nlzone_color_classification[self.classification]

    def update_classification(self):

        old_classification = self.classification

        # Case1: If we are already at the highest level there is nothing to update.
        if self.classification == NLZONE_CURRENT_LAYER_SIG_HOLDER or self.classification == NLZONE_OTHER_LAYER_SIG_HOLDER:
            return

        # Case2: If we are at level 0, see if there is something we can do.
        #        It is only a matter of having enough signatures
        if self.classification == NLZONE_UNCLASSIFIED:
            if len(self) < self.candidate_threshold:
                return
            else:
                self.classification = NLZONE_SIG_CANDIDATE

        # Finally if the display was a success, we need to know :)
        if old_classification != self.classification and self.debug:
            print(f"[debug] nl_zone.updated-classification: {old_classification} to {self.classification}")

class NonLinearZones(list):

    def __init__(self, iterable=[], dnn_obj=None, candidate_threshold=8, layer_id=0, pseudo_collision=False, debug=False):
        super().__init__(str(item) for item in iterable)
        self.candidate_threshold = candidate_threshold
        self.dnn_obj = dnn_obj
        self.pseudo_collision = pseudo_collision
        assert(dnn_obj)
        self.debug = debug
        self.layer_id = layer_id
        self.signature_length = len(self.dnn_obj.get_neuron(layer_id, 0)[0])
        self.projection_matrix = np.random.randn(256, self.signature_length)
        self.min_distance = 16
        self.truncation = 0

    def enable_debug(self):
        self.debug = True

    def disable_debug(self):
        self.debug = False

    def get_candidate_threshold(self):
        return self.candidate_threshold

    def set_candidate_threshold(self, threshold):
        self.candidate_threshold = threshold

    def get_mindistance(self):
        return self.min_distance

    def set_mindistance(self, min_distance):
        self.min_distance = min_distance

    def set_truncation(self, truncation):
        self.truncation = truncation

    def get_truncation(self):
        return self.truncation

    def get_dnn(self):
        return self.dnn_obj

    def set_dnn(self, dnn_obj):
        self.dnn_obj = dnn_obj

    def get_nr_zones(self):
        return self.__len__()

    def get_zone(self, i):
        return self[i]

    def compute_hash(self, signature):
        '''
        Application of:
        https://proceedings.mlr.press/v80/kang18b/kang18b.pdf
        '''
        assert(self.projection_matrix is not None)
        x = np.asarray(signature)
        proj = self.projection_matrix.dot(x)  # projection aléatoire
        bits = (proj >= 0).astype(np.uint8)   # signe -> 0/1
        signature = 0
        for b in bits:
            signature = (signature << 1) | int(b)
        return signature

    def find_best_zone(self, candidate_signature):
        '''
        Application of:
        https://proceedings.mlr.press/v80/kang18b/kang18b.pdf
        '''
        # TODO: add an hash_table for quick wins.

        hash_candidate = self.compute_hash(candidate_signature)
        best_d = None
        best_zone_id = None
        for i in range(self.get_nr_zones()):
            hash_zonei = self.get_zone(i).get_hash()
            d_i = hamming_distance(hash_candidate, hash_zonei)
            if best_d is None or d_i < best_d:
                best_d = d_i
                best_zone_id = i

        best_signature = self.get_zone(best_zone_id).get_hyperplan_signature()
        return best_d, best_signature, best_zone_id

    def append(self, elements):

        if not isinstance(elements, list):
            print("[BUG] nl_zones.append: Only accepts list of candidates or list of zone elements.")
            sys.exit(-1)

        if self.debug:
            print(f"[debug] nl_zones.add_candidate({len(elements)} elements)")
        for element in elements:
            if isinstance(element, NonLinearZone):
                # This is mostly used for faking non linear zones.
                # This is useful for simulation when we don't want to
                # redo the whole sieving process to test specific params.
                self.add_zone(element)
            else:
                self.add_candidate(element)

    def add_zone(self, zone):
        super().append(zone)

    def add_candidate(self, candidate):
        '''
        Adds a candidate in the list.
        '''
        if len(candidate) != 2:
            print("[BUG] nl_zones.add_candidate: Only accepts a candidate element (Xi,hyperplan_signature).")
            sys.exit(-1)

        if self.debug:
            print(f"[debug] nl_zones.add_candidate({candidate[1]})")

        if self.get_nr_zones():
            if self.debug:
                print("[debug] nl_zones.add_candidate: Let's try to put it first in already created zones.")
            _, candidate_signature = candidate
            _, best_signature, best_idx = self.find_best_zone(candidate_signature)
            norm_product = np.linalg.norm(candidate_signature) * np.linalg.norm(best_signature)
            dot_product = np.dot(candidate_signature, best_signature)
            similarity = dot_product / norm_product
            err = np.abs(np.abs(similarity))
            if np.abs(err) > 0.999:
                if self.debug:
                    print(f"[debug] nl_zones.add_candidate: so we found {best_signature}")
                self.get_zone(best_idx).append(candidate)
                return

        if self.get_nr_zones():
            if self.debug:
                print("[debug] nl_zones.add_candidate: candidate did not fit!")
        else:
            if self.debug:
                print("[debug] nl_zones.add_candidate: First zone will be created!")

        if self.debug:
            print(f"[debug] nl_zones.add_candidate: Creating a new zone for {candidate[1]}")
        new_nlzone = NonLinearZone(debug=self.debug, layer_id=self.layer_id, proj_mat=self.projection_matrix, pseudo_collision=self.pseudo_collision)
        new_nlzone.set_candidate_threshold(self.candidate_threshold)
        if self.get_truncation():
            new_nlzone.is_truncated = True
        new_nlzone.append(candidate)
        self.add_zone(new_nlzone)

    def display(self, apply_color, lower_threshold=NLZONE_SIG_CANDIDATE, upper_threshold=NLZONE_LAST):
        """
        This function filters, sorts and then displays the NL zones.
        Filter criterion:
            NLZONE_OTHER_LAYER_SIG_HOLDER   = 4
            NLZONE_CURRENT_LAYER_SIG_HOLDER = 3
            NLZONE_SIG_HOLDER               = 2
            NLZONE_SIG_CANDIDATE            = 1
            NLZONE_UNCLASSIFIED             = 0
        """

        def truncate_signature(sig, maximum=5):
            if len(sig) > maximum:
                L = [ str(sig[i]) for i in range(maximum) ]
                s = ", ".join(L)
                return f"[{s},...]"
            else:
                return sig

        classifications = list(range(NLZONE_FIRST, NLZONE_LAST+1))
        classifications.reverse()
        filtered_classifications = list(filter(lambda x: x >= lower_threshold and x <= upper_threshold, classifications))
        i = 0
        print("[+] NonLinearZones:")
        for classification in filtered_classifications:
            nl_zones = self.get_zones_of_type(classification)
            for zone in nl_zones:
                color = zone.get_classification_color()
                classification_str = zone.get_classification(as_str = True)
                eta = '\u03b7ij'
                if zone.layer_id == 0:
                    s = f"\t-> nl_zone {i}: {len(zone)} elements, hyperplan/{eta} - {truncate_signature(zone.get_neuron_signature())}"
                    if zone.get_neuron_bj() is not None:
                        s += f' bj:{zone.get_neuron_bj()}'
                    if zone.get_neuron_a0() is not None:
                        s += f' a0:{zone.get_neuron_a0()}'
                    if zone.get_neuron_sign():
                        sign = zone.get_neuron_sign()
                        s += f' sign:{sign}'
                else:
                    L = [ f"\t-> nl_zone {i}: {len(zone)} elements\n" ]
                    L.append(f"\t\thyperplan - {truncate_signature(zone.get_hyperplan_signature())}")
                    if zone.get_hyperplan_bj() is not None:
                        L.append(f" bj:{zone.get_hyperplan_bj()}")
                    if zone.get_neuron_signature():
                        L.append(f"\n\t\t{eta} - {truncate_signature(zone.get_neuron_signature())}")
                        if zone.get_neuron_bj() is not None:
                            L.append(f' bj:{zone.get_neuron_bj()}')
                        if zone.get_neuron_a0() is not None:
                            L.append(f' a0:{zone.get_neuron_a0()}')
                        if zone.get_neuron_sign():
                            sign = zone.get_neuron_sign()
                            L.append(f' sign:{sign}')
                    s = ''.join(L)
                print(f"{s} [tag:{apply_color(classification_str,color)}]")
                i += 1
        if i == 0:
            print("\t[ Empty list with this filter ]")

    def get_zones_of_type(self, classification):
        return list(filter(lambda x: x.get_classification() == classification, self))

    def get_hyperplan_signatures_of_type(self, classification):
        nl_zones = self.get_zones_of_type(classification)
        signatures = [ nl_zone.get_hyperplan_signature() for nl_zone in nl_zones ]
        return signatures

    def get_neurons_signatures_of_type(self, classification):
        nl_zones = self.get_zones_of_type(classification)
        signatures = [ nl_zone.get_neuron_signature() for nl_zone in nl_zones ]
        return signatures

    ###
    # Classification
    ###

    def update_classification(self):
        """
        Small method to force the classification of all the elements (NonLinearZone)
        of the list.
        """
        for zone in self:
            zone.update_classification()
