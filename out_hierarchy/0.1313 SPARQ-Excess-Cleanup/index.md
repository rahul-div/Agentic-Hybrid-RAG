## 0.1313 SPARQ Excess Cleanup

SPARQ's Heuristic Solve generates excess on one or more SKUs at the end of the run. This is not consumed till the end of the planning horizon. Following are some of the reasons for this:

- l Supply carried forward to the JIT bucket and the excess generated during lot size planning at an upstream SKU cannot be used when build ahead is triggered for a downstream SKU. This creates excess.

- l In spite of material being available to meet the stock order and forecast requirements, and the forecast can be met with the stock order release, the application produces SKUs to meet both the stock order and forecast.
- l Demands with higher priority in later time buckets with one or more lot-sized supply methods in its supply path : The lot-sized excess created by the later demand cannot be used to meet the earlier demands of lower priority. This can cause multiple lot-sized plans when only one can meet the lower and higher priority demands.

To clean up the excess generated, an excess cleanup heuristic runs after planning for all demands in incremental what-if plans. During planning, the heuristic identifies the SKUs in which excess is generated. At the end of the planning, the heuristic iterates through these SKUs downstream to upstream and performs excess cleanup as follows:

1. The excess lots that are not consumed till the end of the planning horizon, are identified for each SKU.
2. All supply plans that consume supply from this SKU in time buckets later than the excess lots production and generate new supply plans upstream, are identified.
3. The excess lot is pegged to the supply plans associated with this SKU and the new supply plans are cleaned up.
4. The released excess is moved upstream. Hence, the capacity and material is released, so other demands can use them during the incremental planning.

The upstream cleanup is executed only to the extent of lot-size. Excess can be retained at the SKU downstream of the lot-sized supply method. The algorithm considers supply plans on primary and alternate SKU with equal priority and cleans them accordingly.

To enable this functionality, do the following in SRE\_NODE\_CONFIG\_PROPS for the node configuration that is being used to start SPARQ:

1. Set the SMART\_EXCESS\_CLEANUP parameter to true .
2. Set the EXCESS\_CLEANUP\_MODE parameter to END .

