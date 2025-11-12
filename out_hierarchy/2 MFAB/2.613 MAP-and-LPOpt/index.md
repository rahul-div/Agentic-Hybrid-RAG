## 2.613 MAP and LPOpt

Select the Generate Supply and Demand Links option in the Generate Master Plan (MAP) and Generate Master Plan (LpOpt) process pages, to assign supply orders to demand orders and update the OrderLink and IndDmdLink tables. You can also run the Generate Supply and Demand Links or Generate Supply and Demand Links with Priority processes to link demands and supplies.

The detailed capacity pegging information for all orders such as, Customer Order, Forecast Order, Safefty Stock Order, and Demand Excess Supply, is populated in the ResLoadIndDmdLink table based on the following fields of the Generate Master Plan (MAP) and Generate Master Plan (LpOpt) process pages.

- l Generate Capacity Pegging : By default, the check box is deselected. If it is deselected, capacity pegging information is not exported into the ResLoadIndDmdLink table. If the check box is selected, Generate Unused Capacity Pegging is deselected, and Res:PeggingSw is 1 , detailed resource load information is exported into the ResLoadIndDmdLink table; records pertaining to unutilized resource capacity is not exported into the ResLoadIndDmdLink table.
- l Generate Unused Capacity Pegging : This check box is enabled only when Generate Capacity Pegging is selected. By default, the check box is deselected. If Generate Capacity Pegging is selected, Generate Unused Capacity Pegging is selected, and Res:PeggingSw is 1 , detailed resource load information is exported into the ResLoadIndDmdLink table; records pertaining to unutilized resource capacity are also exported into the ResLoadIndDmdLink table.

The default value of Res:PeggingSw is 1 . If pegging information is not necessary, for a resource, you can set the Res:PeggingSw to 0.

Pegging records for all resource types except the Storage resource can be exported into the ResLoadIndDmdLink table.

