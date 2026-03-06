#!/bin/sh

export CHEAT_MODE=0
export PARAM=""

# 2. Analyse des arguments de la ligne de commande
while [[ $# -gt 0 ]]; do

    case $1 in
        --cheat)
        CHEAT_MODE=1
        PARAM="${PARAM}${PARAM:+ }$1"
        shift # On passe à l'argument suivant
        ;;
        --turbo)
        # Turbo mode (C backend)
        PARAM="${PARAM}${PARAM:+ }$1"
        shift
        ;;
        --stats)
        PARAM="${PARAM}${PARAM:+ }$1"
        shift
        ;;
    *)
        # Unhandled option for now.
        shift
        ;;
    esac
done

if [ $CHEAT_MODE -eq 1 ];
    then echo "******** CHEATING ENABLED ****************"
fi

echo "--- TESTS #1 ---"
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 1 --color --skip-bj --skip-a0 --af selu,silu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 2 --color --skip-bj --skip-a0 --af gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 --af gelu,silu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 --af gelu,silu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 --af gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 --af selu,silu,gelu $PARAM

echo "--- TESTS #2 ---"
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 2 --color --skip-bj --skip-a0 --af gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 2 --color --skip-bj --skip-a0 --af gelu,gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 --af gelu,silu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 --af gelu,gelu,gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 25 --bound 128 --iterations 128 --seed 1 --color --skip-bj --skip-a0 --af selu,silu,gelu,gelu $PARAM

echo "--- TESTS #3 ---"
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 1 --color --skip-bj --skip-a0 --af selu,silu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 2 --color --skip-bj --skip-a0 --af gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 --af gelu,silu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 --af gelu,silu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 --af gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 --af selu,silu,gelu $PARAM

echo "--- TESTS #4 ---"
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 128 --seed 1 --color --skip-bj --skip-a0 --af gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 128 --seed 2 --color --skip-bj --skip-a0 --af gelu,gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 --af gelu,gelu,gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 --af gelu,gelu,gelu,gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 5 --color --skip-bj --skip-a0 --af gelu,gelu,gelu,gelu,gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 5 --color --skip-bj --skip-a0 --af gelu,gelu,gelu,gelu,gelu,gelu,gelu,gelu $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 5 --color --skip-bj --skip-a0 --af gelu,silu,selu,mish,silu,gelu,mish,mish $PARAM
time python model_stealer.py --attack --layer 0 --instance 26 --bound 128 --iterations 128 --seed 5 --color --skip-bj --skip-a0 --af gelu,relu,selu,mish,silu,gelu,mish,gelu $PARAM
