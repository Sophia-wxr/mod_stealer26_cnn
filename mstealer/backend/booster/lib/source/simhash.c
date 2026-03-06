#include <stdint.h>
#include <stdio.h>

int hamming_distance(uint64_t a, uint64_t b) {
    return __builtin_popcountll(a ^ b);
}

#if 0
int main(int argc, char **argv)
{
    
    printf("h = %d\n", hamming_distance(1,3));
    printf("h = %d\n", hamming_distance(128,3));
}
#endif
