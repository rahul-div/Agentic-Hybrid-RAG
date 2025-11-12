## 0.685 Modeling using Obsolete Supersession

For any promotions, such as movie-based promotions, or those associated with a specific event, the promotional version of the product must be launched on a specific date regardless of the inventory level of the base product (this circumstance is referred to here as a hard cut over). However, the cut over from the promotional product back to the base product happens only upon the complete exhaustion of the inventory of the promotional product (this circumstance is referred to here as a soft cut over). This scenario is modeled in Masterplanning or ESP as follows:

Assuming that the promotional product is launched on 11/1 and is expected to last until 12/1, the DFUto-SKU map is set up in the DFUToSKU table as follows (only the relevant columns are illustrated):

| DmdGroup   | DmdUnit   | Item   | Eff   | Disc   |   Alloc Factor |   Conv Factor |   SupersedeSw |
|------------|-----------|--------|-------|--------|----------------|---------------|---------------|
| ALL        | BASE      | BASE   |       | 11/1   |              1 |             1 |             0 |
| ALL        | BASE      | PROMO  | 11/1  | 12/1   |              1 |             1 |             0 |
| ALL        | BASE      | BASE   | 12/1  |        |              1 |             1 |             1 |

On the transition from BASE to PROMO (second row in the previous table), the DFUToSKU:SupersedeSw is set to 0, indicating that the demands of PROMO are non- supersedable (this row models the hard cut over), whereas on the transition from PROMO to BASE (third row), the SupersedeSw is set to 1, indicating that the demands of BASE are supersedable after 12/1 (this models the soft cut over).

The Supersession table is used to model the soft cut over from PROMO to BASE based on the depletion of the inventory of PROMO.

| Item   | AltItem   | Loc   | Eff   | Disc   | AltItem Priority   | UseUntil Level   | Respect SSLevels   | DmdUsage Rule   |
|--------|-----------|-------|-------|--------|--------------------|------------------|--------------------|-----------------|
| BASE   | PROMO     |       | 12/1  |        |                    |                  |                    |                 |

In this case, the Supersession logic plans PROMO first and then plans BASE, using up any excess inventory of PROMO to satisfy the demands of BASE on or after 12/1.

