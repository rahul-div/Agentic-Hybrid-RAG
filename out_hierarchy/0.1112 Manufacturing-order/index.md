## 0.1112 Manufacturing order

Consider a manufacturing order where:

- l The order starts and finishes in the same time bucket.
- l The related ProductionMethod has only one ProductionStep, whose ProdRate is 1 and FixedResReq is 0.
- l The system calculates the resource loading time this way:

where

1000

1

resource load = .

— +0 = 1000

out - handling resource load =

minimum resource loading time =

resource load order quantity

Sourcing : OutHandlin gRate

1000

resource capacity

1

For example, suppose a planned order for 1000 units of SKU 1 is run on Resource A, whose capacity in each weekly time bucket is 2000. Sourcing : TransRate

<!-- formula-not-decoded -->

Sourcing: InHandlingRate

The planned order requires half of the capacity of one weekly time bucket, or 3.5 days.

