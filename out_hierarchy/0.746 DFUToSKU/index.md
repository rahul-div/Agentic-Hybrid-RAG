## 0.746 DFUToSKU

| DmdGroup   | DmdUnit Item   | DmdUnit Item   |        | Eff    |   Disc Factor |   Conv Factor |   SupersedeSw |
|------------|----------------|----------------|--------|--------|---------------|---------------|---------------|
| All        | Base           | Base           |        | 15-Oct |             1 |             1 |             0 |
| All        | Base           | Promo          | 15-Oct | 15-Dec |             1 |             1 |             1 |

| DmdGroup   | DmdUnit   | Item   | Eff    | Disc   |   Alloc Factor | Conv Factor   |   SupersedeSw |
|------------|-----------|--------|--------|--------|----------------|---------------|---------------|
| All        | Base      | Base   | 15-Dec |        |              1 |               |             1 |

On the transition from BASE to PROMO (second row in the previous table) the SupersedeSw is set to 1 , indicating that the demands of the PROMO are supersedable. On the transition from PROMO to BASE (third row), the SupersedeSw is set to 1 , indicating that demands of the BASE are supersedable after 15th December.

The Supersession table is used to model the partially hard cut over from BASE to PROMO as well as the soft cut over from PROMO to BASE based on the depletion of inventory of the PROMO:

