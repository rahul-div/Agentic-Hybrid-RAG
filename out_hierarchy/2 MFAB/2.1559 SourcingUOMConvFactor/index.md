## 2.1559 SourcingUOMConvFactor

| Dest     | Item   |   Ratio | Source     |   Source Category |   Source UOM |   Target Category |   Target UOM | Trans Mode   |
|----------|--------|---------|------------|-------------------|--------------|-------------------|--------------|--------------|
| New York | Ribbon |     300 | California |                10 |       200002 |                30 |       200001 | Truck        |

Note : StdUOM, UOM, SourceUOM, and TargetUOM are user-defined values. For more information, see the Enterprise Supply Planning Reference Guide .

In this example, two categories are defined in the UOMCategory table: Length with Category ID: 30 and Weight with Category ID: 10. In the UOM table UOMs for the categories in the UOMCategory table are defined: Meters, Yards, and Pounds. Meters is the standard UOM for the category Length and Pounds is the standard UOM for the category Weight. For UOM Yards, the ratio of 0.8969 is defined, which is the conversion factor between Yards and the standard UOM Meters. That is, 1 Meter = 0.8969 Yards.

In the UOMCategoryConvFactor, the conversion ratio between the source category:Weight (Pounds) to the target category: Length (Yards) is defined as 333. That is, 1 Pound (UOM ID: 200002) = 333 Yards (UOM ID: 200001).

The conversion factor can also be defined as sourcing specific in the SourcingUOMConvFactor table. For example, in the SourcingUOMConvFactor Table for the item Ribbon from the source location California

to the destination location NewYork the ratio of 300 is defined. That is, 1 Pound = 300 Yards. For any UOM, the algorithm first determines whether sourcing-specific conversion factor is defined in the SourcingUOMConvFactor table. If the sourcing-specific conversion factor is available, then this ratio is taken for the conversion. Otherwise, the algorithm locates the conversion factor for that UOM in the UOMCategoryConvFactor table.

