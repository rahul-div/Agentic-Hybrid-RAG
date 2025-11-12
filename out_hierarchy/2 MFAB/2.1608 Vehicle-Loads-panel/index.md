## 2.1608 Vehicle Loads panel

The VehicleLoads panel displays the vehicle load and vehicle load line information using the columns selected in Vehicle Load and Vehicle Load Line Properties for the designated search. The vehicle loads and vehicle load lines are displayed in separate header columns. The vehicle load lines are collapsed initially. You can expand to see the vehicle load line corresponding to a vehicle load.

You can modify the data in the grid depending on the type of column.

Fill to Capacity : Provide an option for each Vehicle Load to select 'Fill to Capacity'. The system grabs RecShips from the RecShip grid one at a time in the order the RecShips are sorted in the grid. RecShips are loaded onto the VL if they meet the normal criteria (Transmode, Source, and Dest). The option checks the existing Push/Pull/Lock settings to determine if the moved RecShips adjust VL dates or a RecShip cannot be loaded because of AvailtoShip criteria (in Pull mode). When finished, display all the warning messages that apply.

The system loads RecShips until the VL reaches as close to 100% capacity as possible for the most constrained UoM (checking all UoMs for the Transmode irrespective of CheckCapSw on TransModeCap). If needed, the last RecShip to load on the VehicleLoad can be split (if some of the quantity will fit but not all).

Check the Sourcing: SplitQty field for that item/source/dest/transmode to ensure that the split quantity meets this minimum increment.

Split Quantity defines the minimum increment by which a RecShip that corresponds to this sourcing row can be split. It is defined in terms of Item: DefaultUOM.

Highlight load line as committed /uncommitted : Display a visual indicator to show whether the load line is committed or planned.

Assign : You can assign vehicle load lines to a vehicle load by dragging and dropping the RecShips/ existing vehicle load lines to a vehicle load.

Note : You can assign multiple vehicle load lines from a vehicle load to another. Multiple vehicle load lines across vehicle loads cannot be assigned to a vehicle load.

Respecting Order Opt loads: The vehicle loads specific to an Order Optimization order is displayed. All the menus (Add, Copy, and Delete) for vehicle load lines of an order optimization load will be disabled. You can only edit the ShipDate and ArrivDate for the displayed vehicle loads and vehicle load lines for Order Opt loads.

Note : When navigating from the order details page, the application displays the Point to Point Load manager page irrespective of the default settings in Properties page.

You cannot unassign order optimization vehicle load lines to a RecShip and vice-versa. Similarly, you cannot move order optimization vehicle load lines to any order load lines. As with normal load, Load Totals graph and grid is automatically updated on selection of a single order optimization load. However, if any RecShip is also selected, those RecShips will not be considered for the load totals calculation.

