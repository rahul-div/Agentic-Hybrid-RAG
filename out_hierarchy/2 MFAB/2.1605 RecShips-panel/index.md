## 2.1605 RecShips panel

The RecShips panel displays RecShip information using the columns selected in RecShip Properties for the designated search.

You can modify the data in the grid depending on the type of column.

Also, you can drag and drop a column in the RecShip panel.

Highlight load line as committed /uncommitted : Display a visual indicator to show whether the load line is committed or planned.

Split RecShip : Split a RecShip. When a vehicle load with selected RecShips exceeds maximum capacity and there are no other RecShips that can be utilized to fit in the vehicle load, spilt RecShip is used to optimize the vehicle load. Select a RecShip and right-click to open the Split RecShip pop-up window. The split of a RecShip must be a multiple of the Min Split Qty displayed in the window. The min split quantity is calculated based on the default UOM. If you specify a value more than the min split quantity, the system rounds to the nearest multiple of the min split quantity, as long as it is not greater than the Original Qty. The split RecShip is added in the first row of the RecShip panel, if no sort is defined.

Note : The split option is enabled only if the sourcing split factor is greater than 0.

