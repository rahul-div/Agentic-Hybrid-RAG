## 2.358 Chapter 4. Generate a master plan

|   Category | Category Description     |   Objective | Objective Description                                                                  |   Qualifier Group | QualifierGrou p Description     | Qualifier   | Qualifier Description   |
|------------|--------------------------|-------------|----------------------------------------------------------------------------------------|-------------------|---------------------------------|-------------|-------------------------|
|         11 | Minimize operation plans |          70 | Minimize Operation Plans in supply chain post Normalization with the TimeWeight factor |               112 | Item-Source- Dest- SupplyMethod | 10          | Dest                    |
|         11 | Minimize operation plans |          70 | Minimize Operation Plans in supply chain post Normalization with the TimeWeight factor |               112 | Item-Source- Dest- SupplyMethod | 11          | SupplyMethod            |
|         11 | Minimize operation plans |          70 | Minimize Operation Plans in supply chain post Normalization with the TimeWeight factor |               113 | Supply method group             | 2           | Group                   |
|         11 | Minimize operation plans |          70 | Minimize Operation Plans in supply chain post Normalization with the TimeWeight factor |               114 | None                            |             |                         |

|   Category | Category Description     |   Objective | Objective Description                                                                  |   Qualifier Group | QualifierGrou p Description   | Qualifier   | Qualifier Description   |
|------------|--------------------------|-------------|----------------------------------------------------------------------------------------|-------------------|-------------------------------|-------------|-------------------------|
|         11 | Minimize operation plans |          70 | Minimize Operation Plans in supply chain post Normalization with the TimeWeight factor |               121 | Custom                        | 18          | Custom Syntax           |
|         12 | Profit optimization      |          54 | Maximize profit                                                                        |               100 | Layer                         | 1           | Layer                   |
|         12 | Profit optimization      |          54 | Maximize profit                                                                        |               114 | None                          |             |                         |
|         12 | Profit optimization      |          54 | Maximize profit                                                                        |               121 | Custom                        | 18          | Custom Syntax           |
|         13 | Cost                     |          55 | Minimize the cost                                                                      |               100 | Layer                         | 1           | Layer                   |
|         13 | Cost                     |          55 | Minimize the cost                                                                      |               114 | None                          |             |                         |
|         13 | Cost                     |          55 | Minimize the cost                                                                      |               121 | Custom                        | 18          | Custom Syntax           |
|         14 | Shelf life               |          59 | Respect shelf life                                                                     |               114 | None                          |             |                         |
|         14 | Shelf life               |          59 | Respect shelf life                                                                     |               121 | Custom                        | 18          | Custom Syntax           |
|         15 | Production Smoothing     |          60 | Meet Production smoothing bands for resource                                           |               108 | Stage                         | 7           | Stage                   |
|         15 | Production Smoothing     |          60 | Meet Production smoothing bands for resource                                           |               114 | None                          |             |                         |

|   Category | Category Description   |   Objective | Objective Description                        |   Qualifier Group | QualifierGrou p Description   |   Qualifier | Qualifier Description             |
|------------|------------------------|-------------|----------------------------------------------|-------------------|-------------------------------|-------------|-----------------------------------|
|         15 | Production Smoothing   |          60 | Meet Production smoothing bands for resource |               115 | ProdSmooth Band               |          13 | ProdSmooth Band                   |
|         15 | Production Smoothing   |          60 | Meet Production smoothing bands for resource |               116 | ProdSmooth Band and Stage     |           7 | Stage                             |
|         15 | Production Smoothing   |          60 | Meet Production smoothing bands for resource |               116 | ProdSmooth Band and Stage     |          13 | ProdSmooth Band                   |
|         15 | Production Smoothing   |          60 | Meet Production smoothing bands for resource |               117 | Res and ProdSmooth Band       |           8 | Res                               |
|         15 | Production Smoothing   |          60 | Meet Production smoothing bands for resource |               117 | Res and ProdSmooth Band       |          13 | ProdSmooth Band                   |
|         15 | Production Smoothing   |          60 | Meet Production smoothing bands for resource |               121 | Custom                        |          18 | Custom Syntax                     |
|         16 | Campaign Planning      |          61 | Campaign Planning                            |               118 | Campaign Qualifier            |          14 | Maximize demand satisfaction - w1 |
|         16 | Campaign Planning      |          61 | Campaign Planning                            |               118 | Campaign Qualifier            |          15 | Minimize lateness - w2            |

|   Category | Category Description   |   Objective | Objective Description                        |   Qualifier Group | QualifierGrou p Description   | Qualifier   | Qualifier Description         |
|------------|------------------------|-------------|----------------------------------------------|-------------------|-------------------------------|-------------|-------------------------------|
|         16 | Campaign Planning      |          61 | Campaign Planning                            |               118 | Campaign Qualifier            | 16          | Minimize operation plans - w3 |
|         16 | Campaign Planning      |          61 | Campaign Planning                            |               118 | Campaign Qualifier            | 17          | Minimize inventory - w4       |
|         16 | Campaign Planning      |          61 | Campaign Planning                            |               121 | Custom                        | 18          | Custom Syntax                 |
|         16 | Campaign Planning      |          62 | Minimize campaign minimum quantity violation |               114 | None                          |             |                               |
|         16 | Campaign Planning      |          62 | Minimize campaign minimum quantity violation |               121 | Custom                        | 18          | Custom Syntax                 |
|         16 | Campaign Planning      |          72 | Campaign Planning start marker               |               114 | None                          |             |                               |
|         16 | Campaign Planning      |          73 | Campaign Planning end marker                 |               114 | None                          |             |                               |
|         17 | Product Mix            |          63 | Product Mix bucket violation                 |               108 | Stage                         | 7           | Stage                         |
|         17 | Product Mix            |          63 | Product Mix bucket violation                 |               109 | Res                           | 8           | Res                           |
|         17 | Product Mix            |          63 | Product Mix bucket violation                 |               114 | None                          |             |                               |
|         17 | Product Mix            |          63 | Product Mix bucket violation                 |               121 | Custom                        | 18          | Custom Syntax                 |

|   Category | Category Description   |   Objective | Objective Description              |   Qualifier Group | QualifierGrou p Description   | Qualifier   | Qualifier Description   |
|------------|------------------------|-------------|------------------------------------|-------------------|-------------------------------|-------------|-------------------------|
|         17 | Product Mix            |          64 | Product Mix cumulative violation   |               108 | Stage                         | 7           | Stage                   |
|         17 | Product Mix            |          64 | Product Mix cumulative violation   |               109 | Res                           | 8           | Res                     |
|         17 | Product Mix            |          64 | Product Mix cumulative violation   |               114 | None                          |             |                         |
|         17 | Product Mix            |          64 | Product Mix cumulative violation   |               121 | Custom                        | 18          | Custom Syntax           |
|         18 | WIP Flush              |          65 | WIP Flush start marker             |               114 | None                          |             |                         |
|         18 | WIP Flush              |          65 | WIP Flush start marker             |               121 | Custom                        | 18          | Custom Syntax           |
|         18 | WIP Flush              |          66 | Minimize Fresh Starts              |               114 | None                          |             |                         |
|         18 | WIP Flush              |          66 | Minimize Fresh Starts              |               121 | Custom                        | 18          | Custom Syntax           |
|         18 | WIP Flush              |          67 | WIP Flush end marker - Upper bound |               114 | None                          |             |                         |
|         18 | WIP Flush              |          67 | WIP Flush end marker - Upper bound |               121 | Custom                        | 18          | Custom Syntax           |
|         18 | WIP Flush              |          68 | WIP Flush end marker - Lower bound |               114 | None                          |             |                         |
|         18 | WIP Flush              |          68 | WIP Flush end marker - Lower bound |               121 | Custom                        | 18          | Custom Syntax           |

