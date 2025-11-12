## 0.1343 Plan Review :

- l This is a constrained mode, due to non-availability of the capacity at the primary path, SPARQ will not be able to generate plans for the upstream buffers - Order #2231.
- l There is a firm arrival of 100 units with Source Status as 1 for WIP\_FG1@WIP\_DC\_B.

- l The Supply Plan for the intermediate WIP is generated in tune with the incoming firm arrival of 100 units through the secondary production method (PM2).
- l As primary resources are constrained, and capacity for resources is available at alternate, the SPARQ solver plans upstream WIP Planning on alternates.
- l The netted planned purchase orders of 80 units consuming available inventory of RM at the upstream buffer of the supply chain. In this use case, on hand inventory of 20 units are consumed first and then places an additional order of 80 units to support the WIP planning for upstream buffers.

