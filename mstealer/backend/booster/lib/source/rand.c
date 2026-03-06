#include "dnn.h"
#include <gsl/gsl_rng.h>
//~ #include <gsl/gsl_randist.h>
#include <math.h>

double get_random_double()
{
    int res = rand();
    return (double)res/(double)RAND_MAX;
}

gsl_vector *get_random_vector(int size, int bound)
{
    double new_bound;
    gsl_vector *x = gsl_vector_alloc(size);
    double sign_float = get_random_double();
    size_t i;

    if(sign_float < 0.5)
        new_bound = -bound * get_random_double();
    else
        new_bound = bound * get_random_double();
    for(i=0; i<x->size; i++) {
        gsl_vector_set(x, i, new_bound*get_random_double());
    }
    return x;
}

extern gsl_rng * r;

void get_random_vector2(gsl_vector *x, int bound)
{
    size_t i;
    double new_bound;
    double sign_float = get_random_double();
#if 0 // code à utiliser de préférence.
    for(i=0; i<x->size; i++) {
        double val = gsl_rng_uniform(r) * 2 * bound - bound;
        //~ printf("DPU: %f\n", val);
        gsl_vector_set(x, i, val);
    }
#endif
#if 1
    if(sign_float < 0.5)
        new_bound = -2*bound * get_random_double();
    else
        new_bound = 2*bound * get_random_double();
    for(i=0; i<x->size; i++) {
        gsl_vector_set(x, i, new_bound*get_random_double());
    }
#endif
    return;
}
