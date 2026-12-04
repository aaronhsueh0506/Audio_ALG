/* The alignment-edge rule of the hybrid model as the tests count it: a hop is an edge when its event says `changed`, or
 * when `solid` turns from false to true after a first hop was seen. */

#ifndef AIAEC_TEST_ALIGN_EDGE_H
#define AIAEC_TEST_ALIGN_EDGE_H

#include "aiaec.h"

typedef struct EdgeRule { int had, prev; } EdgeRule;

/* 1 when the hop with event `e` is an edge; carries the rule's state to the next hop. */
static inline int edge_step(EdgeRule *r, const AiaecAlignEvent *e)
{
    const int edge = e->changed || (r->had && !r->prev && e->solid);
    r->had = 1;
    r->prev = e->solid;
    return edge;
}

#endif /* AIAEC_TEST_ALIGN_EDGE_H */
