## 2.1527 Step I: Determine if using look-ahead RecShips is allowed

The algorithm reaches this step if the current load does not meet the load satisfaction criteria (Step H failed). In Step H, the system evaluated each load that was constructed using MustGo recommended shipments and flagged them as failed if they failed to meet the load satisfaction criteria. This step determines if using look-ahead recommended is allowed. You define whether using look-ahead recommended shipments is a valid strategy by setting Sourcing:UseLookAheadSw.

- l If the system determines that using look-ahead recommended shipments to fill failed loads is allowed (Sourcing:UseLookAheadSw is set to Yes), it tries to fill failed loads to an acceptable level, Step J.
- l If the system determines that using look-ahead recommended shipments to fill failed loads is not allowed (Sourcing:UseLookAheadSw is set to No), it verifies if using alternate transportation modes is a valid strategy, Step L.

