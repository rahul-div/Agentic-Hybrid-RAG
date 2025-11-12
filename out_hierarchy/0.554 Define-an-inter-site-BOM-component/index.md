## 0.554 Define an inter-site BOM component

Manufacturing operation at a location can consume material from another location. In this case, in the BOM table that defines the Bill of Materials, the components and the produced items are at different locations. Similarly, it is possible to replace a particular component by an alternate component from another location.

To specify that a subordinate item is at another location, enter the location where the subordinate item exists in BOM: SubordLoc.

To specify that the alternate of a subordinate item is at another location, enter the location where the alternate item exists inAltBOM:AltSubordLoc.

- l The dependent demand for an inter-site BOM component is placed at the location where the inter-site component exists.
- l If BOM: SubOrdLoc is populated, but the corresponding SubOrd (item) at SubOrdLoc (location) SKU does not exist in the SKU table, the corresponding BOM record is not sent to the planning engine even if there is a valid Subord at Loc SKU.
- l If BOM: AltSubordLoc is populated, but the corresponding AltSubOrd at AltSubOrdLoc SKU does not exist, the corresponding AltBOM record is not sent to the planning engine even if there is a valid AltSubord at Loc SKU.
- l If the intermediate production step of a ProductionMethod consumes an inter-site BOM component, you can use BOM:ConsumStepNum to specify in which step the BOM component is consumed. BOM: ConsumStepNum must match with the ProductionStep: StepNum. Otherwise, all components are loaded at the first production step of a production method. For example, if a production method has three production steps with the step numbers as 1, 2, and 3 and the BOM table has three records with BOM: ConsumStepNum as 1 ( SubOrd: RM1), 2 (SubOrd:RM2), and 3 (SubOrd:RM3), RM1 is attached to the production step with step number 1 , RM2 with step number 2, and RM3 with step number 3. If the BOM table has three records with BOM: ConsumStepNum as 1, 4, and 3, all components (RM1, RM2, and RM3) are loaded in the first production step.

