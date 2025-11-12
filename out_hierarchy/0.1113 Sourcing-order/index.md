## 0.1113 Sourcing order

In this example, the supply is replenished by sourcing instead of manufacturing, and:

- l NetworkTransLeadTime is 2 days.
- l An order for 1000 units has a lead time of 2 days.
- l Network:LoadTime is 0.

The system calculates the resource loading time this way:

where

The order uses Resources whose daily capacities in all time periods are:

| Resource            |   Daily capacity |   ProdRate |
|---------------------|------------------|------------|
| RO (outhandling)    |             2000 |          1 |
| RT (transportation) |             1000 |          1 |
| RI (inhandling)     |             4000 |          1 |

total order quantity

ProdRate out -handling resource load = 1000

1

2+2+==2.75

minimum out -handling resource loading time = 1000

2000

The system calculates minimum loading times for each of those Resources in the following way:

transportation resource load = = 2000 1

in -handling resource load = 1000

= 1000 1

4000 4 The total minimum loading time for the order, in days, is:

minimum in -handling resource loading time = 1000

1+2+4=2.75

The total minimum loading time for the order, in days, is:

