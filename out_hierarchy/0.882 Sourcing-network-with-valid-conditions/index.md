## 0.882 Sourcing network with valid conditions

A network between two locations is valid when the SKU.OHPost date is within the range of Sourcing.Eff and Sourcing.Disc.

<!-- image -->

The Hist data at the RDC is calculated as follows:

CDC

100+20%(200+10%(100))

200+(10%(100))

Hist data of the CDC

Hist data of the RDC

Sourcing. Factor of the RDC *Hist data

Sourcing. Factorof the CDC

of the store

<!-- image -->

*(aggregated Hist data of the

Valid conditions for Sourcing Eff and Disc are as follows:

| 1/1/1970     | 1/1/2010    | 1/1/2020   |
|--------------|-------------|------------|
| Eff and Disc | OHPost      |            |
| Eff          | OHPost      | Disc       |
| Disc         | Eff         | OHPost     |
|              | Eff/ OHPost | Disc       |

