## 0.807 Notes:

- l Coverage duration logic is applicable for the supplies created by Calculate Master Plan (plan order, plan arrival and plan purchase). It excludes scheduled and firm supplies such as scheduled receipt, firm plan order, vehicle load line, firm plan arrival, purchase order, and firm plan purchase.
- l While editing or moving the plan orders through Master Planner workbench, you are not restricted to move them on coverage duration start or adding multiple Plan orders within the coverage duration. Whenever plan orders are moved or added, they are not aggregated.
- l When ProductionMethod:SplitOrderSw is set to true for daily inventory visibility, the supplies within coverage duration are not aggregated and there are not a single supply for each SKU, for each supply method within a coverage duration.

- l When the plan orders within a coverage duration are aggregated, their respective dependent demands and resource loads are not aggregated. The parent sequence number and parent scheduled date for all the dependent demands are the aggregated supply sequence number and supply scheduled date respectively. The supply sequence number of all resource loads is the aggregated supply sequence number for a plan order.
- l Coverage duration functionality is supported with SKU Based planning only.

The Order Postponement functionality is turned off when the supply method max quantity is greater than 0.

