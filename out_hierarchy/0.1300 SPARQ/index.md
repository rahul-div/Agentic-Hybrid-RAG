## 0.1300 SPARQ

In SPARQ, there is a limited support for this functionality.

It is enabled by configuring the SKU:StorableSw value in the database. SKUs with this field as '1' will be marked for Push Planning. The functionality is enabled based on the NOCARRY\_CLEANUP\_LIMITED parameter in SRE\_NODE\_CONFIG\_PROPS.

The Push Planning in SPARQ is triggered at the end of the base plan and also at the end of every incremental plan. The logic works as following:

1. Identifies all the SKUs and the corresponding lots which have Produce Time earlier than Consume Time and stores them in a local cache. This is done when the lots are persisted to the lot cache.
2. After the demand planning is completed, gets the SKUs linked to these lots.
3. Sorts the SKUs from upstream to downstream.
4. For each of the SKUs, gets the points in the Stock Profile where the consumption is happening one or more days after the production. Hence, creating a temporary excess.
5. For each of the above points, gets the consuming plan and its start time and the producing plan end time.
6. If the full production plan at that point is linked to the consuming plan, then expedite the full plan, so that the temporary excess is cleaned at this SKU and pushed to the downstream SKU.

7. If only partial plan needs to be expedited to remove the temporary excess, then expedite only the partial plan. This will be done by:
- a. Creating a new plan earlier.
- b. Relinking the partial consumption to the new production plan.
- c. Reduce the old production plan to the extent of the newly created one and cleanup all the linked upstream plans.

Following are the prerequisites for no-carry SKUs push planning:

- l Next level SKUs of a no-carry SKU must not have capacity constraints
- l Next level SKUs of a no-carry SKU must not have lot-size constraints
- l No-carry SKUs are not part of an assembly
- l No-carry SKUs must not have any excess at the end of imports
- l Stock orders are modeled on the no-carry SKUs

