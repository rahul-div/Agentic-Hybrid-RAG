## 2.1544 Step H: Fill loads using look-ahead RecShips

The algorithm reaches this step if it has determined that using look-ahead recommended shipments is allowed (Step G). The system tries to fill the failed loads identified in Step F with look-ahead recommended shipments, as follows:

1. Sorts the failed loads by VehicleLoad:ShipDate, earliest to latest, into a list.
2. For each load in the list, starting with the first,
- a. Sorts all valid look-ahead recommended shipments for this load by priority. See Lookahead recommended shipments.
- b. Starting with the first eligible look-ahead shipment, loads the shipment, in order of priority, until one of the following conditions is met:
5. l The load satisfaction criteria is met.
6. l There are no more look-ahead shipments.
- c. If the load satisfaction criteria are met for this load, the system closes the load by removing its failed status.
- d. If the load satisfaction criteria can not be met with this load despite trying to load lookahead recommended shipments, unloads all look-aheads from this load (restores the lookaheads, but keeps the Must Go recommended shipments on the load) and flags the load as failed.
3. Repeats these steps for the next load.

