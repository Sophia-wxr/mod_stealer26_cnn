import booster
import numpy as np

def test1():
    print("============ test1 =================")
    dnn1 = booster.create_instance22()
    for i in range(10):
        c = np.array([0.0]*4)
        booster.F(dnn1, np.array([30.54, 31.14+i, 35.55+3*i, 7.70]), c)
        print(c)

def regroup(seq, n, input_dim):
    return [seq[i*(input_dim*2):(i+1)*(input_dim*2)] for i in range(n)]

def test2():
    print("============ test2 =================")
    dnn2 = booster.create_instance51()
    data,nr_records = booster.FastSiever(dnn2, 20000, 1024, 0.1, 1e-2, seed=1, truncation=8, verbose=0)
    print("nr_records", nr_records)
    input_dim = booster.dnn_get_input_dimension(dnn2)

    # ~ Xi = data[:input_dim]
    # ~ Sig = data[input_dim:input_dim+input_dim]

    L = regroup(data, nr_records, input_dim)
    sigs = [ L[i][input_dim:] for i in range(len(L)) ]
    print(len(sigs))

# ~ test1()
# ~ test2()

def test3():

    noisy_sigs = [
        [1.0, 1.836723562469341, -1.496078210015192, -1.2497227802501003],
        [1.0, 5.229364193546327, -2.456802245827617, -0.8463221331036398],
        [1.0, -0.008241195015151415, -1.4722681034636527, 0.9734488358933071],
        [1, 0.2674136311990941, -1.4758306412880593, 0.6412975455658321],
        [1.0, 0.9471020871661068, -1.2441497782313375, -1.355438655008214],
    ]

    print("============ test3 =================")
    dnn2 = booster.create_instance22()
    for i in range(len(noisy_sigs)):
        ret, new_sig = booster.FastLZA(dnn2, noisy_sigs[i], verbose=False)
        if ret == 0:
            mij,bj = new_sig
            print(mij,bj)

test3()
