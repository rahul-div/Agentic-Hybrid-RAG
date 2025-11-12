## 2.1531 Step M: Determine if alternate transmodes are allowed

The algorithm reaches this step if using look-ahead recommended shipments is not a valid strategy for this lane. (Step I failed.)

The system can use an alternate transportation mode for a recommended shipment, which on the current transportation mode is considered to be a failed load. However, it must determine whether using alternate transportation modes is a valid strategy. You can define whether using alternate transportation modes is valid using Network:UseAltTransModeSw.

- l If Network:UseAltTransmodeSw is set to Yes, the system determines that using alternate transportation modes is allowed. It then retrieves all MustGo recommended shipments considered to be failed loads on the current transportation mode, and creates a list (Step N).
- l If Network:UseAltTransmodeSw is set to No, the system determines that using alternate transportation modes is not allowed and it cannot do anything about the failed loads on the current transportation mode. So it generates exceptions corresponding to these failed loads. It then goes to the next transportation mode and tries to build loads with recommended shipments whose primary transportation mode is the next transportation mode (fails Step O and goes to Step D).

