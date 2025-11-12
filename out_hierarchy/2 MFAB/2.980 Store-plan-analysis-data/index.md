## 2.980 Store plan analysis data

While generating the master plan, you may have imported some supply chain information from other systems (for example, customer orders, scheduled receipts, or vehicle load quantities), while other information is recalculated by the Calculate Master Plan process (for example, planned orders, planned arrivals, or planned purchases).

Plan Analysis dynamically calculates its information based on this data each time the Plan Analysis page is refreshed. This same information can be written to the SKUProjStatic table and is only recalculated when you run the Store SKU Projection process (see Store SKU Projections process page) with the SKU Projection Columns option selected. See the SKUProjStatic table for descriptions of all SKU projection calculations in Plan Analysis.

Plan Analysis also allows you to view SKU statistics. Similar to SKU projections, SKU statistics can also be written to a static table, the SKUStatStatic table. To store this information in this table, run the Store SKU Projection process with the SKU Statistics Columns option selected.

