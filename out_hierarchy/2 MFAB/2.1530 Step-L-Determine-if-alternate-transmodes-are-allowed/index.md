## 2.1530 Step L: Determine if alternate transmodes are allowed

The algorithm reaches this step if, in spite of using look-ahead recommended shipments, the system still found failed loads. Using look-ahead shipments does not resolve all failed loads. (Step K failed.)

The system can use an alternate transportation mode for a recommended shipment, which on the current transportation mode is considered to be a failed load. However, first, it must determine whether or not using alternate transportation modes is a valid strategy. You can define whether using alternate transportation modes is valid using Network:UseAltTransModeSw.

- l If Network:UseAltTransmodeSw is set to Yes, the system determines that using alternate transportation modes is allowed. It then retrieves all the MustGo recommended shipments considered to be failed loads on the current transportation mode, and creates a list (Step N).
- l If Network:UseAltTransmodeSw is set to No, the system determines that using alternate transportation modes is not allowed and it cannot do anything about the failed loads on the current transportation mode. It goes to the next transportation mode and tries to build loads with recommended shipments whose primary transportation mode is the next transportation mode (fails Step O and goes to Step D).

