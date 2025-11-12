## 0.686 Modeling using Circular Supersession

In some cases, you may want to launch the promotional product based on the depletion of inventory of the base product. However, because of marketing considerations, the cut over from the base to the promotional product cannot be delayed beyond a certain date (referred to here as a partially hard cut over). In this case, the cut over from the base to the promotional product occurs either based on the complete depletion of inventory of the base product or on a certain user-defined date, whichever happens earlier. Also, the return to the base product is based on the complete depletion of the inventory of the promotional product. This scenario is modeled in Masterplanning or ESP as follows:

Assuming that the promotion can be started anywhere between 10/15 and 11/15, but the promotion must be started on 11/15, and assuming that the user anticipates the promotion to end approximately on 12/15, the DFUToSKU table (only the relevant columns are shown) is set up as follows:

| DmdGroup   | DmdUnit   | DmdUnit   | Item   | Eff   |   Disc |   Alloc Factor |   Supersede Sw |
|------------|-----------|-----------|--------|-------|--------|----------------|----------------|
| ALL        | BASE      | BASE      |        | 10/15 |      1 |              1 |              0 |
| ALL        | BASE      | PROMO     | 10/15  | 12/15 |      1 |              1 |              1 |
| ALL        | BASE      | BASE      | 12/15  |       |      1 |              1 |              1 |

On the transition from BASE to PROMO (second row in the previous table) the SupersedeSw is set to 1, indicating that the demands of PROMO are supersedable. Also, on the transition from PROMO to BASE (third row), the SupersedeSw is set to 1, indicating that demands of BASE are supersedable after 12/15.

The Supersession table is used to model the partially hard cut over from BASE to PROMO as well as the soft cut over from PROMO to BASE based on the depletion of inventory of PROMO:

| Item   | AltItem   | Eff   | Disc   | AltItem Priority   | UseUntil Level   | Respect SSLevels   | Dmd Usage Rule   |
|--------|-----------|-------|--------|--------------------|------------------|--------------------|------------------|
| PROMO  | BASE      | 10/15 | 11/15  |                    |                  |                    |                  |
| BASE   | PROMO     | 12/15 |        |                    |                  |                    |                  |

There are two relationships in the Supersession table, one for the transition from BASE to PROMO and the other for the transition from PROMO to BASE. Note that the discontinue date (Disc) on the row modeling the transition from BASE to PROMO is 11/15, indicating that the supplies of BASE cannot be used to satisfy the supersedable demand of PROMO after 11/15 (in other words, the partially hard cut over).

There is a crucial difference between the way Supersession logic within Masterplanning or ESP treats this case and the way it treats the first promotional supersession case. This is because there are bidirectional relationships in the Supersession table (both from BASE to PROMO and PROMO to BASE). In this case, the independent demands for PROMO and BASE items should be prioritized in the following order to efficiently utilize the inventory of both BASE and PROMO items:

1. BASE item demands before 10/15
2. PROMO item demand after between 10/15 and 11/15
3. BASE item demand after 12/15

One implication of this difference is that in the latter case, while Calculate Masterplan logic consumes PROMO supply to meet BASE demand after 12/15 before ordering a BASE replenishment, if both BASE and PROMO supply are available, Calculate Masterplan uses the BASE supply first to meet local or distribution demands, prior to using up the remaining PROMO supply. Similarly, during the period from 10/15 to 11/15, if both BASE and PROMO supplies are available at a given location, Calculate Masterplan logic uses the PROMO supply first before using the remaining BASE supply.

