## 0.1285 Scheduled receipt with wastage qty

| Item   | Loc   |   Qty | Scheddate   | NonStorableWastageqty NonStorableWastagedate   |
|--------|-------|-------|-------------|------------------------------------------------|
| BOM    | X     | 10000 | 7/20/2015   | 10000 7/21/2015                                |

If non-storable supply is not completely consumed by its parent/s due to its parent capacity constraint, SKU exception 6421 is generated with wastage quantity.

