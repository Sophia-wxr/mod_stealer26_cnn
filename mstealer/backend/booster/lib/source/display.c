#include "dnn.h"

void DISPLAY_vector(gsl_vector *v, char *prefix)
{
    size_t i;
    if(prefix)
        printf("%s", prefix);
    for(i=0; i<v->size; i++){
        printf("%.*e ", DECIMAL_DIG, gsl_vector_get(v, i));
    }
    printf("\n");
}
