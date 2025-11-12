## 2.1428 Plan Analysis page

Use the Plan Analysis page to review distribution plans for your supply chain. You can view demand and supply for products at varying levels of detail, from total demand, total supply and projected on-hand to detailed demand and supply components.

The page displaying SKU projections can be configured with two primary views:

- l Normal view : In this mode, SKU Projection data for a given target SKU is displayed on the top half of the page and SKU Projection data for SKUs that are related to the target SKU is displayed on the bottom half of the page.
- l Alternate view : In this mode, no related SKUs are displayed and you can select multiple target SKUs to be displayed at one time.

In the first case, aggregation only applies to the set of related SKUs. In the second case, aggregation applies to the target SKUs (that is, SKUs in the data search).

In the normal view, the Plan Analysis page allows you to view multiple SKUs at the same time by providing the following two main regions on the page:

- l Target SKU : The target SKU region is located in the upper portion of the page.
- l Related SKUs : The related SKUs region is located in the lower portion of the page. The related SKUs region consists of four tabs:
- o Sources and Subordinates
- o Destinations and Parents
- o Ultimate Sources and Subordinates
- o Ultimate Destinations and Parents
- o SKU demand group

Note : These regions are displayed only after a search has been run.

The target SKU region and each related SKU tab provide a header/column/row grid grouped by a combination of SKU, SKU projection column, and date (SKU, COLUMN, DATE). So, depending on the properties set in the Plan Analysis Properties page for the target SKU: General tab, there are six possible groupings by which you can display data in the Plan Analysis grids for the target SKU and related SKUs.

Plan Analysis is also supported in two modes, Scenario and Live. While Plan Analysis live mode is a readonly view, you can switch to the scenario mode to make changes to certain SKU parameters, recalculate the plan and recommended shipments, and view the new results. You can save the new parameters or plan results to the database.

Note : You must set up appropriate values in SKU, SKUDemandParam, SKUPlanningParam, SKUPerishableParam, SKUSafteyStockParam, and SKUDeploymentParam, DmdGroup,SKUDmdGroupParam tables to generate Calculate Plan results.

