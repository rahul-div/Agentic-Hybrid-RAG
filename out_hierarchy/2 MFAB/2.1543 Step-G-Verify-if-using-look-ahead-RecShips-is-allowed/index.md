## 2.1543 Step G: Verify if using look-ahead RecShips is allowed

The algorithm reaches this step if the current load does not meet the load satisfaction criteria (Step F failed). In Step F, the system evaluated each load that was constructed using MustGo recommended shipments and flagged them as failed if they failed to meet the load satisfaction criteria. This step verifies that using look-ahead recommended is allowed. You define whether using look-ahead recommended shipments is a valid strategy by setting LaneGroup:UseLookAheadSw.

- l If the system determines that using look-ahead recommended shipments to fill failed loads is allowed (LaneGroup:UseLookAheadSw is set to Yes), it tries to fill failed loads to an acceptable level, Step H.
- l If the system determines that using look-ahead recommended shipments to fill failed loads is not allowed (LaneGroup:UseLookAheadSw is set to No), it writes outputs to the database, Step J.

