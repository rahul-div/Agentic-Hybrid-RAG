## 0.1466 Limitations

- l The demand based attributes can only over ride the supply methods' attribute. Subordinate level attributes (attribute in AltBom or AltProductionStep) is not implemented.

- l Demand attribute based planning can override the lead time specified for certain operations in the input data. To specify the lead time attribute for an independent demand order, the supply method must be a single-step supply method.
- l Demand attribute based planning can override the material constraints imposed by the NoNewSupplyDate values defined for the supply methods. The NoNewSupplyDate attribute for an independent demand order cannot decrease the NoNewSupplyDate value defined for the supply method. For example, if the NoNewSupplyDate value for the supply method is 3rd Jan 2016, the NoNewSupplyDate attribute for an independent demand order cannot be 1st Jan, 2016.
- l In demand attribute based planning, in the case of WIP supply , safety stock planning, and EOH cleanup run, the pegging of supply to demand may generate incorrect links.
- l During planning, if attributes are defined for a demand order, the supply path chosen is based on the priority attribute. If the priority, lead time, and no new supply date attributes are defined for a demand order, in the chosen path, the corresponding alternate priority, lead time and no new supply dates are overridden.

