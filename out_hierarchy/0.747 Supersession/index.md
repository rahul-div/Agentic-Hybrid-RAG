## 0.747 Supersession

| Item   | AltItem   | Eff    | Disc   |
|--------|-----------|--------|--------|
| Promo  | Base      | 15-Oct | 15-Nov |
| Base   | Promo     | 15-Dec |        |

There are two relationships in the Supersession table, one for the transition from BASE to PROMO and the other from PROMO to BASE. Note that the discontinue date ( Disc ) on the row modeling the transition from BASE to PROMO is 15 November, indicating that the supplies of the BASE cannot be used to satisfy the supersedable demand of PROMO after 15th November (partially hard cut over).

There is a crucial difference between the way Supersession logic treats this case and the way it treats the obsolete supersession case. This is because there are bidirectional relationships in the Supersession table (both from BASE to PROMO and PROMO to BASE). The Supersession logic uses the BASE supply only if the PROMO Supply is unavailable for a PROMO demand.

One implication of this while Calculate Master Plan process consumes PROMO supply is to meet BASE demand after 15th December before ordering a BASE replenishment, if both BASE and PROMO supply are available, Calculate Master Plan uses the BASE supply first to meet local or distribution demands, before using the remaining PROMO supply. Similarly, during the period from 15th October to 15th November, if both BASE and PROMO supplies are available at a specific location, Calculate Master Plan process uses the PROMO supply first before using the remaining BASE supply.

