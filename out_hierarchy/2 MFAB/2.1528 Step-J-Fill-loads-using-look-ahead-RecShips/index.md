## 2.1528 Step J: Fill loads using look-ahead RecShips

The algorithm reaches this step if it has determined that using look-ahead recommended shipments is allowed (Step I). The system tries to fill the failed loads identified in Step H with look-ahead recommended shipments, as follows:

1. Sorts the failed loads by VehicleLoad:ShipDate, earliest to latest, into a list.
2. For each load in the list, starting with the first:
- a. Sorts all valid look-ahead recommended shipments for this load by priority (see Lookahead recommended shipments).
- b. Starting with the first eligible look-ahead shipment, loads the shipment, in order of priority, until one of the following conditions is met:
5. l The load satisfaction criteria is met.
6. l There are no more look-ahead shipments.
- c. If the load satisfaction criteria is met for this load, the system either:
8. l Closes the load by removing its failed status.
9. l If any recommended shipments originally belonged to a failed list of a previous transportation mode, removes the shipment from the failed list (see Step N for details on failed lists) of the original transportation mode if the quantity was fully loaded. Otherwise, reduces the quantity of the recommended shipment on the failed list by the loaded quantity.
10. l If the load satisfaction criteria can not be met with this load despite trying to load look-ahead recommended shipments, unloads all look-aheads from this load (restore the look-aheads, but keep the Must Go recommended shipments on the load) and flag the load as failed.
3. Repeats these steps for the next load.

