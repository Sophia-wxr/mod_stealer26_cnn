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
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 64 --seed 2 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 64 --seed 3 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 64 --seed 4 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 --af selu $PARAM
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 --af silu $PARAM
time python model_stealer.py --attack --layer 0 --instance 22 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 --af mish $PARAM

echo "--- TESTS #2 ---"
time python model_stealer.py --attack --layer 0 --instance 23 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 23 --bound 128 --iterations 64 --seed 2 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 23 --bound 128 --iterations 64 --seed 3 --color --skip-bj --skip-a0 $PARAM 
time python model_stealer.py --attack --layer 0 --instance 23 --bound 128 --iterations 64 --seed 4 --color --skip-bj --skip-a0 $PARAM 

echo "--- TESTS #3 ---"
time python model_stealer.py --attack --layer 0 --instance 24 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 24 --bound 128 --iterations 64 --seed 2 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 24 --bound 128 --iterations 64 --seed 3 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 24 --bound 128 --iterations 64 --seed 4 --color --skip-bj --skip-a0 $PARAM

echo "--- TESTS #4 ---"
time python model_stealer.py --attack --layer 0 --instance 24 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 --af mish $PARAM
time python model_stealer.py --attack --layer 0 --instance 24 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 --af silu $PARAM
time python model_stealer.py --attack --layer 0 --instance 24 --bound 128 --iterations 64 --seed 1 --color --skip-bj --skip-a0 --af selu $PARAM

echo "--- TESTS #5 ---"
time python model_stealer.py --attack --layer 0 --instance 31 --bound 128 --iterations 128 --seed 1 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 31 --bound 128 --iterations 128 --seed 2 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 31 --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 31 --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 $PARAM
time python model_stealer.py --attack --layer 0 --instance 31 --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 --af selu,silu  $PARAM
