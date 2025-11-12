## 2.643 Aggregate SKU Planning

Aggregate SKUs, which some companies call item families or product families, typically consist of individual finished-good SKUs that share Resources or materials.

You can define an aggregate SKU in Enterprise Supply Planning to ensure that the finished goods are made, moved, or bought together, using the same production methods, materials, or transportation Resources.

For example, in the apparel industry, inventory is typically maintained and customer orders are received for a specific size, color, and style of garment. But supply planners want to make, move, or buy all sizes of a garment in a particular color and style together.

Level3

Level 2

Level1

Level O

Plant

(Stitching location)

Plant

(Stitching location)

Aggregate SKUs, and their finished goods, are defined in the SKU and BOM tables. In a typical apparel industry the SKUs can be defined as shown in the following figure.

Style/Color/Size

<!-- image -->

In the previous diagram, the finished good SKUs (Style/Color/Size) are defined at Level 0, whose demands are aggregated at the Aggregate SKU (Style/Color) at level 1 based on the aggregation duration. The Plant is defined at two levels - Level 2 and Level 3, where the intermediate SKUs of the plant are defined.

The relationship between the Aggregate SKU and the finished good SKUs is defined in the BOM table, and the relationship between the Aggregate SKU and SKUs of the plant is defined in the sourcing tables.

The following information describes a typical business process for aggregate SKU Planning.

- l Aggregate the demands at the aggregate SKU from the finished good SKUs. Run the Fulfillment Calculate Plan process and Enterprise Supply Planning Generate Forecast Orders process.
- l Plan the constrained supply at the aggregate SKU by resource capacity and material availability. Run the Enterprise Supply Planning Calculate Master Plan process.
- l Allocate the aggregate SKU supply to the finished good SKUs demand. Run the Fulfillment Allocate Materials process.
- l Peg the supply to the demands at various levels. Run the Enterprise Supply Planning/Fulfillment Generate Supply and Demand Links based on Priority process.

SKUPlanningParam:

