#!/usr/bin/env python3

import sys
import os
import math
import argparse
# To shutdown some error messages
# - Does not work in Arch Linux and ProtoBuf still complains.
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np

# Internal API.
sys.path.append(".")
from mstealer.libDNN import convert_to_float64, get_mat_layer_i
sys.path.append("./mstealer/backend/booster")
import booster
import mstealer.libDNNLp as libDNNLp
import mstealer.libDNNHp as libDNNHp
from mstealer.nlzone import NonLinearZones, NonLinearZone
from mstealer.siever import Siever
from mstealer.nlzone import NLZONE_CURRENT_LAYER_SIG_HOLDER

# The attacks per say
from mstealer.attack_layer0 import attack0_recover_signatures, attack0_recover_signatures_lp
from mstealer.attack_layer1 import attack1_recover_signatures
from mstealer.attack_layerN import attackN_recover_signatures_peeloff
from mstealer.attack_layerN import attackN_recover_signatures_unmasking
from mstealer.attack_a0 import attack_recover_layer0_a0
from mstealer.attack_bij import attack_recover_bij_method1, attack_recover_bij_layer0_method2

# Display
from mstealer.display import display_init, display_logo, BRIGHT
from mstealer.display import cheat_layer0_bij_recovery

# Configuration
from mstealer.config import GlobalConfig
cfg = GlobalConfig()

# Statistics
from mstealer.stats import Stats
stats = Stats()

###
# MISC - might require to be libified at some point.
###

def apply_signature(sig, pt): # TODO.
    s = 0
    assert len(pt) == len(sig)
    for i in range(len(pt)):
        s += sig[i]*pt[i]
    return s

###
# --attack --layer 0 command - An attack against the first layer
###

def attack_layer0_recover(dnn_obj, target_layer, epsilon, nr_attempts, boundary, truncate=0, turbo=False, skip_sig=False, skip_bj=False, skip_a0=False, siever=None):
    '''
    Attack of the input layer with perfect accuracy (HP).
    HP: Fonctionne bien pour les instance 22, 23, 24.
    LP: Bon fonctionnement.
    '''

    assert target_layer == 0
    print(f"[+] Starting the recovery of {BRIGHT('layer-0')} signatures")
    print(f"\t-> S^0_j recovery [skipped={BRIGHT(skip_sig)}]")
    print(f"\t-> b^0_j recovery [skipped={BRIGHT(skip_bj)}]")
    print(f"\t-> a^0_{{j,0}} recovery [skipped={BRIGHT(skip_a0)}]")

    if not skip_sig:
        print(f"[+] Attempting to recover first the {BRIGHT('layer-0')} signatures")
        ret, layer0_nlzones = attack0_recover_signatures(dnn_obj, epsilon, nr_attempts, boundary, truncate=truncate, turbo=turbo, siever=siever)
        # Display stats
        stats.display()

        if ret:
            print("[!] attack0_recover_signatures() failed for given parameters.")
            sys.exit(-1) # TODO.

        # Early exit?
        if skip_bj and skip_a0:
            sys.exit(0) # TODO. return signatures.

    else:
        # We need to emulate the objects
        print(f"[+] Crafting fake layer{0} NL zones")
        if dnn_obj.is_HP:
            check_NL_boundary=1e-7
        else:
            check_NL_boundary=1e-2

        # We need to create the layer0_nlzones out of nothing.
        sigs_HP_full = dnn_obj.get_signatures(0, no_bj=False)
        sigs_HP = [ sigs_HP_full[i][0] for i in range(len(sigs_HP_full)) ]
        sigs_LP = []
        for i, sig_HP in enumerate(sigs_HP):
            sig_LP = [ convert_to_float64(sig_HP[k]) for k in range(len(sig_HP)) ]
            sigs_LP.append(sig_LP)

        layer0_nlzones = []
        for i, sig in enumerate(sigs_LP):
            nlzone = NonLinearZone([], classification=NLZONE_CURRENT_LAYER_SIG_HOLDER, layer_id=0)
            if dnn_obj.is_HP:
                nlzone.set_candidate_threshold(8)
            else:
                nlzone.set_candidate_threshold(2)
            nlzone.set_neuron_signature(sig)

            points = [ dnn_obj.get_random_point_next_to_hyperplan([sigs_LP[i],0.0], boundary, distance=((-1)**j)*2, check_NL=True, check_NL_boundary=check_NL_boundary) for j in range(8) ]
            nlzone.set_points(points)
            layer0_nlzones.append(nlzone)

    nl_zones = NonLinearZones(dnn_obj=dnn_obj, debug=cfg.dbg_nlzones, layer_id=0)
    nl_zones.set_dnn(dnn_obj)
    for zone in layer0_nlzones:
        nl_zones.append(zone)

    # TODO: break the infinite loop :)
    if not skip_bj:
        # Step2: bi recovery
        print("[+] Recovering affine constants...")
        nr_bij_recovered = sum([ int(zone.get_neuron_bj() is not None) for zone in layer0_nlzones ])
        nr_attempts = 256
        while 1:
            for i, nlzone in enumerate(layer0_nlzones):
                if nlzone.get_classification() == NLZONE_CURRENT_LAYER_SIG_HOLDER and nlzone.get_neuron_bj():
                    continue
                print(f"[debug] attack_layer0_recover: attacking this bij with {nlzone.get_nr_points()} points...")
                bij = attack_recover_bij_layer0_method2(dnn_obj, nlzone, 1e-1, nr_attempts=nr_attempts)
                if not bij:
                    print(f"[!] bij could not be recovered for signature {i}")
                    continue
                print(f"\t-> bij {i}: {bij}")
                nlzone.set_neuron_bj(bij)
                nr_bij_recovered += 1
            cheat_layer0_bij_recovery(dnn_obj, layer0_nlzones, 0)

            if nr_bij_recovered == len(layer0_nlzones):
                break

            siever = Siever(dnn_obj)
            new_nl_zones_candidates, _ = siever.run(256, boundary, epsilon)
            print(f"[debug] attack_layer0_recover: {len(new_nl_zones_candidates)} new zones")
            nl_zones.append(new_nl_zones_candidates)
            layer0_nlzones = nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
            nr_attempts *= 2
    else:
        nij = dnn_obj.get_neurons(0)
        for zone in nl_zones:
            sig = zone.get_neuron_signature()
            sig_idx, orig_sig, _ = dnn_obj.find_signature(sig, 0)
            original_bij = convert_to_float64(nij[sig_idx][1] / nij[sig_idx][0][0])
            zone.set_neuron_bj(original_bij)

    # step3 - recover the a0
    if not skip_a0:
        print("[+] Recovering a0 coefficients...")
        attack_recover_layer0_a0(dnn_obj, layer0_nlzones, epsilon, 0)

###
# --attack --layer 1 --bijection - An attack against the 2nd layer
###

def attack_layer1_recover(dnn_obj, target_layer, epsilon, nr_attempts, boundary, candidate_threshold=8, skip_sig=False, skip_bj=False, skip_a0=False, siever=None):
    '''
    Attack of the layer 1 with good accuracy (LP/HP).
    Idea: Knowing the layer0 and assuming the network is contractive, we
    considere the layer0 a bijection and peels it off. The layer1 becomes
    de facto the 'new layer0'.
    Note: This is merely an approximation of what happens irl since not
    all the neurons of the real layer0 are active at the same time.
    '''

    assert target_layer == 1

    print(f"[+] Starting the recovery of {BRIGHT('layer1')} signatures")
    print(f"\t-> S^{1}_j recovery [skipped={BRIGHT(skip_sig)}]")
    print(f"\t-> b^{1}_j recovery [skipped={BRIGHT(skip_bj)}]")
    print(f"\t-> a^{1}_{{j,0}} recovery [skipped={BRIGHT(skip_a0)}]")

    if not skip_sig:
        print("[+] Attempting to recover the signatures")
        ret, nllayer0_zones, stats = attack1_recover_signatures(dnn_obj, 1, epsilon, nr_attempts, boundary, candidate_threshold=candidate_threshold, siever=siever)
        if ret:
            print("[!] attack1_recover_signatures() failed for given parameters.")
            sys.exit(-1) # TODO.

    # Early exit?
    if skip_bj and skip_a0:
        sys.exit(0) # TODO.

    else:
        # We need to emulate the objects
        print(f"[+] Crafting fake layer-{target_layer} NL zones")

        # We need to create the layer0_nlzones out of nothing.
        sigs_HP_full = dnn_obj.get_signatures(target_layer, no_bj=False)
        sigs_HP = [ sigs_HP_full[i][0] for i in range(len(sigs_HP_full)) ]
        sigs_LP = []
        for i, sig_HP in enumerate(sigs_HP):
            sig_LP = [ convert_to_float64(sig_HP[k]) for k in range(len(sig_HP)) ]
            sigs_LP.append(sig_LP)

        layer1_nlzones = []
        for i, sig in enumerate(sigs_LP):
            nlzone = NonLinearZone([], classification=NLZONE_CURRENT_LAYER_SIG_HOLDER, layer_id=1)
            nlzone.set_candidate_threshold(candidate_threshold)
            nlzone.set_signature(sig)

            points = [ dnn_obj.get_random_point_next_to_hyperplan([sigs_LP[i],0.0], boundary, distance=((-1)**j)*2, check_NL=True, check_NL_boundary=1e-7) for j in range(8) ]
            for p in points:
                ret, delta = dnn_obj.is_in_NL_zone(p, 1e-7)
                assert ret == True

            nlzone.set_points(points)
            layer1_nlzones.append(nlzone)

    nl_zones = NonLinearZones(dnn_obj=dnn_obj, debug=cfg.dbg_nlzones, layer_id=1)
    nl_zones.set_dnn(dnn_obj)
    for zone in layer1_nlzones:
        nl_zones.append(zone)

    if not skip_bj:
        # Step2: bi recovery
        print("[+] Recovering affine constants...")
        nr_bij_recovered = 0
        nr_attempts = 256

        while 1:
            for i, nlzone in enumerate(layer1_nlzones):
                if nlzone.get_classification() == NLZONE_CURRENT_LAYER_SIG_HOLDER and nlzone.get_bj():
                    continue
                if cfg.dbg_layer1:
                    print(f"[debug] attack_layer1_recover: attacking this bij with {nlzone.get_nr_points()} points...")
                bij = attack_recover_bij_layer0_method2(dnn_obj, nlzone, 1e-1, nr_attempts=nr_attempts)
                if not bij:
                    print(f"[!] bij could not be recovered for signature {i}")
                    continue
                print(f"\t-> bij {i}: {bij}")
                nlzone.set_bj(bij)
                nr_bij_recovered += 1
            cheat_layer0_bij_recovery(dnn_obj, layer1_nlzones, target_layer)

            if nr_bij_recovered == len(layer1_nlzones):
                break

            siever = Siever(dnn_obj)
            new_nl_zones_candidates, _ = siever.run(256, boundary, epsilon)
            if cfg.dbg_layer1:
                print(f"[debug] attack_layer1_recover: {len(new_nl_zones_candidates)} new zones")
            nl_zones.append(new_nl_zones_candidates)
            layer1_nlzones = nl_zones.get_zones_of_type(NLZONE_CURRENT_LAYER_SIG_HOLDER)
            nr_attempts *= 2
    else:
        nij = dnn_obj.get_neurons(target_layer)
        for zone in nl_zones:
            sig = zone.get_neuron_signature()
            sig_idx, orig_sig, _ = dnn_obj.find_signature(sig, target_layer)
            original_bij = convert_to_float64(nij[sig_idx][1] / nij[sig_idx][0][0])
            zone.set_bj(original_bij)

    # step3 - recover the a0
    # ~ if not skip_a0:
        # ~ print("[+] Recovering a0 coefficients...")
        # ~ attack_recover_a0v2(dnn_obj, layer1_nlzones, epsilon, 0)


###
# --attack --layer N - An attack against the 2nd and more layer
###

def attack_layerN_recover(dnn_obj, target_layer, epsilon, nr_attempts, boundary, candidate_threshold=4, skip_sig=False, skip_bj=False, skip_a0=False, siever=None, with_peeling=False):
    '''
    Attack of the layer N with good accuracy (HP only for now).
    Idea: Knowing the previous layer, we can know which neuron is (almost)
    active/disabled in a specific region (in the neighboorhood of a target
    point. Therefore we can compute inputs peeling off the first layer.
    Since not all the neurons are active, this will give us a set of partial
    signatures that we then need to combine.
    '''

    assert target_layer > 0
    print(f"[+] Starting the recovery of layer{BRIGHT(target_layer)} signatures")
    print(f"\t-> S^{target_layer}_j recovery [skipped={BRIGHT(skip_sig)}]")
    print(f"\t-> b^{target_layer}_j recovery [skipped={BRIGHT(skip_bj)}]")
    print(f"\t-> a^{target_layer}_{{j,0}} recovery [skipped={BRIGHT(skip_a0)}]")

    if not skip_sig:
        if with_peeling:
            print(f"[+] Attempting to recover first the layer{BRIGHT(target_layer)} signatures [{BRIGHT('peel-off method')}]")
            ret, nllayer0_zones, stats = attackN_recover_signatures_peeloff(dnn_obj, target_layer, epsilon, nr_attempts, boundary, candidate_threshold=candidate_threshold, siever=siever)
        else:
            print(f"[+] Attempting to recover first the layer{BRIGHT(target_layer)} signatures [{BRIGHT('unmasking method')}]")
            ret, nllayer0_zones, stats = attackN_recover_signatures_unmasking(dnn_obj, target_layer, epsilon, nr_attempts, boundary, candidate_threshold=candidate_threshold, siever=siever)
        if ret:
            print("[!] attackN_recover_signatures() failed for given parameters.")
            sys.exit(-1) # TODO.

    # Early exit?
    if skip_bj and skip_a0:
        sys.exit(0) # TODO.

###
# --attack command
###

def run_attack(dnn_obj, epsilon, args):

    display_arguments(args)
    target_layer = args.layer
    siever_iterations=args.iterations
    siever_boundary=args.bound
    siever = Siever(dnn_obj).import_db(args.import_sieving)
    if siever:
        print(f"[+] {args.import_sieving} imported")

    # OK now we can launch the attack
    if target_layer == 0:
        return attack_layer0_recover(dnn_obj, target_layer, epsilon, siever_iterations, siever_boundary, truncate=args.truncate, turbo=args.turbo, skip_sig=args.skip_sig, skip_bj=args.skip_bj, skip_a0=args.skip_a0, siever=siever)
    else:
        # Meant for change
        if not args.hp:
            candidate_threshold = 3
        else:
            candidate_threshold = 2

        if target_layer == 1 and args.bijection:
            if args.instance == 23:
                print("[!] Can't call instance 23 with this technique.")
                exit(1)
            return attack_layer1_recover(dnn_obj, target_layer, epsilon, siever_iterations, siever_boundary, candidate_threshold=2, skip_sig=args.skip_sig, skip_bj=args.skip_bj, skip_a0=args.skip_a0, siever=siever)
        else:
            return attack_layerN_recover(dnn_obj, target_layer, epsilon, siever_iterations, siever_boundary, candidate_threshold=1, skip_sig=args.skip_sig, skip_bj=args.skip_bj, skip_a0=args.skip_a0, siever=siever, with_peeling=args.peeloff)

###
# --siever command
###

def run_siever(dnn_obj, epsilon, args, export_name=None):
    '''
    --siever action.
    A simple wrapper around siever.run().
    Its main use is to import/export sieving results.
    '''

    dynamic_mode = args.bound == 0
    if dynamic_mode:
        boundary = 128
        print(f"[+] Sieving signature candidates using {BRIGHT(args.iterations)} random points and boundary={BRIGHT('auto')}...")
    else:
        boundary = args.bound
        print(f"[+] Sieving signature candidates using {BRIGHT(args.iterations)} random points and boundary={BRIGHT(boundary)}...")

    siever = Siever(dnn_obj)
    if cfg.dbg_siever:
        siever.enable_debug()

    if args.hp:
        nr_reduced_iterations = 256
    else:
        nr_reduced_iterations = 4096
    nr_runs = int(args.iterations / nr_reduced_iterations) + 1

    nl_zones = []
    for i in range(nr_runs):
        new_nl_zones, _ = siever.run(nr_reduced_iterations, boundary, epsilon)
        nl_zones += new_nl_zones
        siever.display()
        if dynamic_mode:
            boundary *= 4
            if boundary > 8192:
                boundary = 128

    '''
    # Temporary code to do stats on the hyperplans.
    for elt in nl_zones:
        xi, sig = elt
        print("Sig:", sig)
    '''

    fname = siever.export_db(fname=export_name)
    print(f"[+] Results exported in {fname} db")

###
# --tests command
###

def run_tests(instance, af_str=None, seed=0):
    '''
    Simple function used to check the consistency between the results
    of the calculation performed by the instances.
    This is meant to be used within a batch script.

    Note: We need to implement the other outputs for the HP. (TODO).
    '''

    print(f"[+] Calculation tests using instance:{BRIGHT(instance)} (af:{BRIGHT(af_str)})")
    # Create the objects
    dnn_obj_hp = libDNNHp.DnnAttackHp(seed=seed)
    dnn_obj_lp = libDNNLp.DnnAttackFloat64(seed=seed)
    dnn_obj_lp_backend = libDNNLp.DnnAttackFloat64(seed=seed)

    # Create the instances
    dnn_obj_hp.create_static_instance(instance=instance)
    dnn_obj_lp.create_static_instance(instance=instance)
    dnn_obj_lp_backend.create_static_instance(instance=instance)
    # Create the booster
    dnn = booster.create_instance(instance)
    dnn_obj_lp_backend.prepare_fast_F(dnn)

    if af_str:
        modify_af(dnn_obj_hp, af_str)
        modify_af(dnn_obj_lp, af_str)
        modify_af(dnn_obj_lp_backend, af_str)

    input_dimension = dnn_obj_hp.get_input_dimension()
    Xi =[ np.random.random()*7 for i in range(input_dimension) ]
    Y0 = dnn_obj_hp.F(dnn_obj_hp.create_point(Xi))
    Y1 = dnn_obj_lp.F(dnn_obj_lp.create_point(Xi))
    Y2 = dnn_obj_lp_backend.F(dnn_obj_lp.create_point(Xi))

    Y0_converted = list(map(lambda x: convert_to_float64(x), list(Y0)))[0]
    Y1_converted = list(map(lambda x: convert_to_float64(x), list(Y1)))[0]
    Y2_converted = list(map(lambda x: convert_to_float64(x), list(Y2)))[0]

    print("\tHP:          ", BRIGHT(Y0_converted))
    print("\tLP(tf.keras):", BRIGHT(Y1_converted))
    print("\tLP(backend) :", BRIGHT(Y2_converted))

###
# --signature command (just because it's convenient)
###

def run_signatures(instance, layer_id, limit=5):

    dnn_obj = libDNNLp.DnnAttackFloat64(seed=0)
    dnn_obj.create_static_instance(instance=args.instance)
    signatures = dnn_obj.get_signatures(layer_id, lead=0)
    neurons = dnn_obj.get_neurons(layer_id)
    sig_len = len(signatures[0][0])

    if args.truncate != 0 and args.truncate < sig_len:
        limit = min(sig_len, args.truncate)
    print(f"[+] Signatures for instance: {BRIGHT(instance)}, layer {BRIGHT(layer_id)}") 
    for j, signature in enumerate(signatures):
        mij,bij = signature
        norm1 = math.sqrt(sum(x*x for x in neurons[j][0])) # TODO.
        if limit:
            print(f"\t-> m^{layer_id}_{j} = {list(map(lambda x: convert_to_float64(x), mij))[:limit]} [...]\tb^{layer_id}_{j} = {bij} [Norm:{norm1:.2f}]")
        else:
            print(f"\t-> m^{layer_id}_{j} = {list(mij)}\tb^{layer_id}_{j} = {bij} [band:{norm1:.2f}]")

    '''
    for j,neuron in enumerate(neurons):
        w = neuron[0]
        norms = []
        for i in range(len(w)):
            w2 = [ w[k]/w[i] for k in range(len(w)) ]
            norm1 = math.sqrt(sum(x*x for x in w2)) # TODO.
            norms.append(norm1)
        print(norms)
    '''

###
# --experimental command (just because it's convenient)
###

def get_LMYi(dnn_obj, Xi, current_layer, non_linearity=True):
    L = []
    M = []
    X0 = Xi
    for layer_idx in range(current_layer):
        nr_neurons_at_li = len(dnn_obj.get_neurons(layer_idx))
        m = []
        for neuron_id in range(nr_neurons_at_li):
            answer, _ = dnn_obj.is_neuron_active_at_Xi2(layer_idx, neuron_id, X0) # TODO.
            m.append(int(answer))
        L += m
        M.append(m)
        X0 = dnn_obj.get_neurons_output(X0, layer_idx, with_nonlinearity=non_linearity)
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

def run_experimental(args, verbose=False):

    def check_inversibility1(args, verbose=False):
        '''
        This shows that we can invert several layers easily.
        '''

        dnn_obj = libDNNLp.DnnAttackFloat64(seed=args.seed)
        dnn_obj.create_static_instance(instance=args.instance)
        input_dimension = dnn_obj.get_input_dimension()
        print(f"[+] Testing how close to inversible the layers are for random points (instance:{args.instance})")
        for ii in range(args.iterations):

            Xi0 = dnn_obj.get_random_point(input_dimension,B=2048)
            for target_layer in range(1,dnn_obj.get_nr_layers()):
                print(f"\t-> layer {target_layer}")
                real_Yi0, real_Mi, _ = get_LMYi(dnn_obj, Xi0, target_layer, non_linearity=True)
                _, fake_Mi, _ = get_LMYi(dnn_obj, Xi0, target_layer, non_linearity=False)
                assert(real_Mi == fake_Mi)
                Mf = get_Mf(dnn_obj, target_layer, real_Mi)
                sim_Yi0 = np.matmul(Mf,Xi0)
                Bf = (real_Yi0-sim_Yi0)
                if verbose:
                    print(f"Bf: {Bf}")
                # At this point we have Mf,Bf and this enough to invert
                # points around Xi
                Xi0 = Xi0 + 0.07*dnn_obj.get_Ei(0, len(Xi0))
                real_Yi0, real_Mi, _ = get_LMYi(dnn_obj, Xi0, target_layer, non_linearity=True)
                fake_Yi0, fake_Mi, _ = get_LMYi(dnn_obj, Xi0, target_layer, non_linearity=False)
                assert(real_Mi == fake_Mi)
                Mf = get_Mf(dnn_obj, target_layer, real_Mi)
                sim_Yi0 = np.matmul(Mf,Xi0)
                x = np.linalg.pinv(Mf) @ (real_Yi0-Bf)
                alt_Yi0 = np.matmul(Mf,x)+Bf
                if verbose:
                    print("Xi", Xi0)
                    print(f"Yi (real): {real_Yi0.tolist()} with Mi:{real_Mi}")
                    print(f"Yi (fake): {np.array(fake_Yi0).tolist()} with Mi:{fake_Mi}")
                    print(f"Yi (simu): {np.array(sim_Yi0).tolist()}")
                    print(f"Alt Yi (from preimage): {np.array(alt_Yi0).tolist()}")
                err = alt_Yi0-real_Yi0
                rms = np.sqrt(np.mean(err**2))
                print(f"rms:{BRIGHT(rms)}")

    def check_inversibility2(args, verbose=False):
        '''
        Now let's see if we can graph a 2nd,3rd derivate using the
        peeling-off. If we can do that then obviously we can apply the
        quotient attack technique.
        '''

        import matplotlib.pyplot as plt
        dnn_obj1 = libDNNLp.DnnAttackFloat64(seed=args.seed)
        dnn_obj1.create_static_instance(instance=22)

        N = 256
        X0 = np.array([12.068901982034204, 97.90154756795084, 90.48772078360855, 75.20519008543464])
        X1 = np.array([1.0240776728257863, 93.78242464494016, 80.23072503422256, 69.25865944824257])
        epsilonVec = X1-X0

        L2 = []
        L3 = []
        L4 = []
        Ei0 = dnn_obj1.get_Ei(0, dnn_obj1.get_input_dimension())
        for i in range(N):
            Xi = X0+(i/N)*epsilonVec
            df1_x0, df2_x0, df3_x0, df4_x0 = dnn_obj1.compute_differentials_order_1234(Xi, 0.1*Ei0, inverse_function=None)
            L2.append(df2_x0)
            L3.append(df3_x0)
            L4.append(df4_x0)
        plt.plot(L2)
        plt.plot(L3)
        plt.plot(L4)
        plt.show()

        dnn_obj2 = libDNNLp.DnnAttackFloat64(seed=args.seed)
        dnn_obj2.create_static_instance(instance=22)

    def find_best_boundary(args, verbose=False):
        '''
        Quick & dirty PoC to find the best B.
        '''

        import matplotlib.pyplot as plt
        import numpy as np

        instance_values = [24, 51]
        boundaries = [ [1, 4, 16, 36, 45, 64, 72, 80, 90, 128, 256, 512, 1024, 4096],
                       [4, 16, 64, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192] ]
        seeds = [[0, 42, 1337, 999], [0, 42]]
        af_names = ["GeLU", "SiLU", "Sigmoid"]
        epsilon = 0.1
        nr_attempts = 256
        d = {}
        fig, axs = plt.subplots(2, len(af_names))
        for i, instance in enumerate(instance_values):
            description = "6x6^5x4" if i == 0 else "100x200^(3)x10"
            for j, af in enumerate(af_names):
                dnn_obj = libDNNLp.DnnAttackFloat64(seed=0)
                dnn_obj.create_static_instance(instance=instance)
                dnn = booster.create_instance(instance)
                input_dimension = dnn_obj.get_input_dimension()
                dnn_obj.prepare_fast_F(dnn)
                dnn_obj.set_activation_function(0,af.lower())
                victory_rates = []
                for boundary in boundaries[i]:
                    nr_true_sigs = 0
                    nr_nl_zones = 0
                    for seed in seeds[i]:
                        dnn_obj.set_seed(seed)
                        ret, layer0_nlzones = attack0_recover_signatures_lp(dnn_obj, epsilon, nr_attempts, boundary, candidate_threshold=2, truncate=8, turbo=args.turbo, nr_iterations_max=1)
                        # ~ nr_true_sigs += stats['nr_layer0'] + stats['nr_layerN'] + stats['nr_candidates'] + stats['nr_sign_holders']
                        # ~ nr_nl_zones += stats['nr_nl_zones']
                    print(f"STATS eps:{epsilon},B:{boundary}, instance:{instance}", nr_true_sigs, nr_nl_zones, nr_true_sigs/nr_nl_zones*100 if nr_nl_zones else 0)
                    victory_rates.append([nr_true_sigs,nr_nl_zones])
                X = [ np.sqrt(input_dimension)*x/np.sqrt(3) for x in boundaries[i]]
                L0 = [ x[0] for x in victory_rates ]
                L1 = [ x[1] for x in victory_rates ]
                axs[i,j].plot(X,L0,label='Valid signatures')
                axs[i,j].plot(X,L1,label='Detected signatures')
                if i==1:
                    axs[i,j].set_xlabel("$||Xi||$ on average")
                axs[i,j].set_xscale("log")
                axs[i,j].set_yscale("log")
                axs[i,j].set_title(f"Target: {description} DNN with {af}")
                axs[i,j].legend()
                d[instance] = victory_rates
        plt.show()
        print("STATS", d)

    def find_best_h(args, verbose=False):
        '''
        '''

        import matplotlib.pyplot as plt
        d_boundary = {22:36, 24:128, 50:768, 51:768}
        seeds = [[0, 42, 1337, 999], [0, 42]]
        instance_values = [22, 51]#, 24, 31 ]
        h_values = [1e-4,1e-3,1e-2,1e-1, 0.2, 0.5, 1]
        nr_attempts = 1#256
        fig, axs = plt.subplots(2)
        for i, instance in enumerate(instance_values):
            description = "6x6^5x4" if i == 0 else "100x200^(3)x10"
            dnn_obj = libDNNLp.DnnAttackFloat64(seed=0)
            dnn_obj.create_static_instance(instance=instance)
            dnn = booster.create_instance(instance)
            dnn_obj.prepare_fast_F(dnn)
            victory_rates = []
            for epsilon in h_values:
                nr_true_sigs = 0
                nr_nl_zones = 0
                for seed in seeds[i]:
                    dnn_obj.set_seed(seed)
                    ret, layer0_nlzones, stats = attack0_recover_signatures_lp(dnn_obj, epsilon, nr_attempts, d_boundary[instance], candidate_threshold=2, truncate=0, turbo=args.turbo, nr_iterations_max=1)
                    nr_true_sigs += stats['nr_layer0'] + stats['nr_layerN'] + stats['nr_candidates'] + stats['nr_sign_holders']
                    nr_nl_zones += stats['nr_nl_zones']
                victory_rates.append([nr_true_sigs,nr_nl_zones])

            L0 = [ x[0] for x in victory_rates ]
            L1 = [ x[1] for x in victory_rates ]
            axs[i].set_xscale("log")
            axs[i].set_yscale("log")
            axs[i].set_xlabel('$\epsilon$')
            axs[i].plot(h_values,L0,label='Valid signatures')
            axs[i].plot(h_values,L1,label='Detected signatures')
            axs[i].set_title(f"Target: {description} DNN with GeLU")
            axs[i].legend()

        plt.show()

    # ~ check_inversibility1(args, verbose=verbose)
    # ~ check_inversibility2(args, verbose=verbose)
    # ~ find_best_h(args)
    find_best_boundary(args)

    sys.exit(1)

###
# output API.
###

def display_arguments(args):
    """
    Displays the list of cli arguments, currently unimplemented.
    """
    return

def display_DNN(dnn_obj, with_coefs=False):
    """
    Displays generic information abour our target.
    This will be especially useful later during log analysis, especially
    when activation functions will be modified.
    """

    # Probably useless at this point.
    if with_coefs:
        print("")
        dnn_obj.display()
        print("")

    input_dim = dnn_obj.get_input_dimension()
    output_dim = dnn_obj.get_output_dimension()
    nr_layers = dnn_obj.get_nr_layers()
    nr_neurons = sum([dnn_obj.get_nr_neurons(i) for i in range(nr_layers)])

    print(f"[+] Description of DNN {BRIGHT(dnn_obj.instance)}: {BRIGHT(input_dim)}x{BRIGHT(output_dim)} with {BRIGHT(nr_layers)} layers and {BRIGHT(nr_neurons)} neurons")
    nr_secret_params = 0
    for i in range(dnn_obj.get_nr_layers()):
        output_dim_layer_i = dnn_obj.get_nr_neurons(i)
        input_dim_layer_i = dnn_obj.get_layer_i_dimension(i)
        nr_bij = output_dim_layer_i
        nr_aijk = input_dim_layer_i*output_dim_layer_i
        activation_function = dnn_obj.get_activation_function(i, as_str=True)
        nr_secret_params += nr_bij + nr_aijk
        print(f"\t layer {i}: nr of neurons: {BRIGHT(output_dim_layer_i)}, input dimension: {BRIGHT(input_dim_layer_i)}, #weights: {BRIGHT(nr_aijk)}, #biases: {BRIGHT(nr_bij)}, af: {BRIGHT(activation_function)}")
    print(f"\t network is contractive: {BRIGHT(dnn_obj.is_contractive())}")
    print(f"\t total number of params to retrieve: {BRIGHT(nr_secret_params)}")

###
# Main()
###

def modify_af(dnn_obj, af_list):
    '''
    Handles the --af argument from the cli.
    This function setups the corresponding activation function choice in the model.
    '''
    tokens = af_list.split(',')
    nr_names = len(tokens)
    nr_layers = dnn_obj.get_nr_layers()
    if nr_names > nr_layers:
        print(f"[!] --af was called with {nr_names} arguments when the DNN only has {nr_layers} layers.")
        sys.exit(-1)
    for i, token in enumerate(tokens):
        try:
            dnn_obj.set_activation_function(i, token)
        except Exception:
            print(f"[!] --af was called with the \"{token}\" argument which appears either incorrect or unimplemented.")
            sys.exit(-1)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    # Universal parameters
    parser.add_argument('--seed', type=int, default=1337 , help='Initial seed')
    parser.add_argument('--instance', type=int, default=22, help='Instance of DNN targeted')
    parser.add_argument('--af', type=str, default=None, help='Set/Change the activation functions of the model by specifying their names in a coma separated list of elements')
    parser.add_argument('--import-sieving', default=None, type=str, help='Loads a previously exported sieving')
    parser.add_argument('--export-sieving', default='db.sv', type=str, help='Loads a previously exported sieving')
    parser.add_argument('--nologo', default=False, help='Disables the main logo', action='store_true')
    parser.add_argument('--early', default=False, help='Enable a timeout mechanism', action='store_true')

    # main actions
    parser.add_argument('--attack', default=False, help='Launch the model stealing attack', action='store_true')
    parser.add_argument('--siever', default=False, help='Do some sieving', action='store_true')
    parser.add_argument('--tests', default=False, help='Do some testing', action='store_true')
    parser.add_argument('--show-model', default=False, help='Display the weights of the model', action='store_true')
    parser.add_argument('--signatures', default=False, help='Display the signatures of the model', action='store_true')
    parser.add_argument('--experimental', default=False, help='Experimental code', action='store_true')

    # display options
    parser.add_argument('--cheat', default=False, help='Enable cheating mode aka verification of the results based on the model (PINK messages)', action='store_true')
    parser.add_argument('--stats', default=False, help='Enable the display of various stats (timings)', action='store_true')
    parser.add_argument('--color', default=False, help='Enable fancy colors in the terminal', action='store_true')
    parser.add_argument('--limit', default=0, type=int, help='Display only the first coefficients of vectors (default is 0: full display)')

    # debug options
    parser.add_argument('--debug-siever', default=False, help='Enable the debugging of the sieving process', action='store_true')
    parser.add_argument('--debug-bj', default=False, help='Enable the bj recovery debugging', action='store_true')
    parser.add_argument('--debug-a0', default=False, help='Enable the a0 recovery debugging', action='store_true')
    parser.add_argument('--debug-gradient', default=False, help='Enable the gradient descent debugging', action='store_true')
    parser.add_argument('--debug-nlzones', default=False, help='Enable the NonLinearZone{s} classes debugging', action='store_true')
    parser.add_argument('--debug-lzones', default=False, help='Enable the LinearZone{s} classes debugging', action='store_true')
    parser.add_argument('--debug-layer0', default=False, help='Enable the Layer0 recovery debugging', action='store_true')
    parser.add_argument('--debug-layer1', default=False, help='Enable the Layer1 recovery debugging', action='store_true')
    parser.add_argument('--debug-layerN', default=False, help='Enable the LayerN recovery debugging', action='store_true')

    # --siever / --attack parameters.
    parser.add_argument('--iterations', type=int, default=256, help='siever: Number of initial iterations when called from the second loop')
    parser.add_argument('--bound', type=int, default=128, help='siever: Boundary parameter related to the size of the coefficients of the X_i candidates (0=dynamic)')

    # --attack specific parameters (for now)
    parser.add_argument('--hp', default=False, help='Use HP (High Precision) instead of LP (Low Precision aka float64)', action='store_true')
    parser.add_argument('--truncate', type=int, default=0, help='Perform a partial fetch of the signatures first (0: no truncation)')
    parser.add_argument('--turbo', default=False, help='Uses the C backend a bit more on LP', action='store_true')
    parser.add_argument('--layer', type=int, default=0, choices=[0, 1, 2, 3], help='Targeted layer')
    parser.add_argument('--skip-sig', default=False, help='Avoid the computation of the S^0_j (signatures)', action='store_true') # Useful to debug quickly the b^0_j recovery.
    parser.add_argument('--skip-bj', default=False, help='Avoid the computation of the b^0_j (biases)', action='store_true') # Useful to debug quickly the b^0_j recovery.
    parser.add_argument('--skip-a0', default=False, help='Avoid the computation of the b^0_j (biases)', action='store_true') # Useful to debug quickly the b^0_j recovery.

    # More specific to --layer N with N > 0
    parser.add_argument('--peeloff', default=False, help='Select the `peeloff` method', action='store_true')
    parser.add_argument('--bijection', default=False, help='Select the `bijection` method, specific for layer1', action='store_true')

    # CNN-specific options (mod_stealer26_cnn)
    parser.add_argument('--cnn-model-dense-tail', type=str, default=None,
                        help='Path to a Keras CNN model; attack its Flatten+Dense tail as a DNN (LP backend only).')
    parser.add_argument('--cnn-model-full', type=str, default=None,
                        help='Path to a Keras CNN model; attack a fully-connected equivalent of the full CNN (LP backend only).')

    # Shortcuts
    args = parser.parse_args()

    # Prepare the debugging flags
    cfg.dbg_siever = args.debug_siever
    cfg.dbg_bij = args.debug_bj
    cfg.dbg_a0 = args.debug_a0
    cfg.dbg_gradient = args.debug_gradient
    cfg.dbg_nlzones = args.debug_nlzones
    cfg.dbg_lzones = args.debug_lzones
    cfg.dbg_layer0 = args.debug_layer0
    cfg.dbg_layer1 = args.debug_layer1
    cfg.dbg_layerN = args.debug_layerN

    display_init(args.color)
    cfg.with_cheat = args.cheat # Cheating mode
    cfg.with_stats = args.stats # Stats mode
    cfg.limit = args.limit      # Sets a limit
    cfg.early_abort = args.early

    # Display the logo
    if not args.nologo:
        display_logo()

    if args.experimental:
        run_experimental(args)
        sys.exit(0)

    if not args.tests and not args.attack and not args.show_model and not args.siever and not args.signatures:
        print("[!] You need to choose an action: --attack, --siever, --tests, --signatures or --show-model")
        sys.exit(0)

    # action #1: --tests
    if args.tests:
        run_tests(args.instance, args.af, args.seed)
        sys.exit(0)

    # action #2: --tests
    if args.signatures:
        run_signatures(args.instance, args.layer)
        sys.exit(0)

    # Prepare the DNN object based on the requested instance or CNN model.
    if args.cnn_model_full is not None:
        if args.hp:
            print("[!] --cnn-model-full is only supported with LP backend (no --hp).")
            sys.exit(1)
        print(f"[+] Loading full CNN and converting to Dense equivalent from {args.cnn_model_full}")
        dnn_obj = libDNNLp.DnnAttackFloat64(seed=args.seed)
        dnn_obj.load_cnn_full_from_path(args.cnn_model_full)
        epsilon = 1e-1
    elif args.cnn_model_dense_tail is not None:
        if args.hp:
            print("[!] --cnn-model-dense-tail is only supported with LP backend (no --hp).")
            sys.exit(1)
        print(f"[+] Loading CNN Dense tail from {args.cnn_model_dense_tail}")
        dnn_obj = libDNNLp.DnnAttackFloat64(seed=args.seed)
        dnn_obj.load_cnn_dense_tail_from_path(args.cnn_model_dense_tail)
        epsilon = 1e-1
    else:
        if args.hp:
            dnn_obj = libDNNHp.DnnAttackHp(seed=args.seed)
            dnn_obj.create_static_instance(instance=args.instance)
            epsilon = 1e-7
        else:
            dnn_obj = libDNNLp.DnnAttackFloat64(seed=args.seed)
            dnn_obj.create_static_instance(instance=args.instance)
            epsilon = 1e-1 # important value
            dnn = booster.create_instance(args.instance)
            dnn_obj.prepare_fast_F(dnn)

    # Deal with the last minute modifications!
    if args.af:
        modify_af(dnn_obj, args.af)

    # action #3: --show-model
    if args.show_model:
        display_DNN(dnn_obj, with_coefs=True)
        sys.exit(0)

    # action #4: --siever
    if args.siever:
        display_DNN(dnn_obj, with_coefs=False)
        run_siever(dnn_obj, epsilon, args)
        sys.exit(0)

    # action #5: --attack
    if args.attack:
        display_DNN(dnn_obj, with_coefs=False)
        try:
            run_attack(dnn_obj, epsilon, args)
        except KeyboardInterrupt:
            print("[!] Interrupted by user, bye.")

        sys.exit(0)
