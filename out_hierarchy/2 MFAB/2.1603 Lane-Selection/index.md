## 2.1603 Lane Selection:

Load Totals: When you run a search or select a TransMode from the Lane Selection pane, the Load Totals pane displays the calculated UOM values. When multiple TransModes exist for a selected Source or Destination in the Lane Selection pane, the Load Totals pane is deactivated. However, when you select vehicle loads that belong to the same TransMode in the Vehicle Loads panel, the Load Totals pane is activated and displays the selected UOMs. UOMs can be displayed in the Load Totals panel only for UOMs which are the standard UOMs for their category(defined as STDUOM in the UOMCategory table).

The Load Totals panel displays all the UOMs defined for the TransMode in the TransModeCap table. By default, when you are at TransMode level in the Lane Selection, the Load Totals calculate considering all the loads under the selected TransMode.

When one Load is selected in the VehicleLoads panel, the UOM information for that load is depicted in graph. The graph displays in Y-Axis (Percentage) and X-Axis (scale). There is a Line on Y-Axis at 100% which indicates MaxCap%. The following colors represent:

- l Yellow: UOMQty is less than MinCap.
- l Green: UOMQty is greater than MinCap and UOMQty is less than MaxCap.
- l Red: UOMQty is greater MaxCap.
- l White: The difference between the UOM% and the MinCap%.

