## 2.340 Default : Mandatory

Run

Qualifier:

OrderBy:

MpaMode:

Layer

Need date ascending

Default

Layer

Time Sensitivity:

Mandatory

Category - Objective - QualifierGroup - Qualifier mapping

On the Define Optimization Goals process page, the data is populated for OptObjectiveSet, OptObjectiveSeq, and OptObjectiveSeqDetail as shown in the following picture.

<!-- image -->

The fields on this user interface are drop-down options.

Note

: The following mappings exist in the application:

- l Specific Objectives are applicable to specific Categories.
- l Specific QualifierGroups are applicable to specific Objectives.
- l Specific Qualifiers are applicable to specific QualifierGroups.

The following table lists the details of mapping.

<!-- image -->

|   Category | Category Description   |   Objective | Objective Description                                         |   Qualifier Group | QualifierGrou p Description   |   Qualifier | Qualifier Description   |
|------------|------------------------|-------------|---------------------------------------------------------------|-------------------|-------------------------------|-------------|-------------------------|
|          1 | Independent demand     |           1 | Maximize independent demand satisfaction for layer            |               100 | Layer                         |           1 | Layer                   |
|          1 | Independent demand     |           1 | Maximize independent demand satisfaction for layer            |               121 | Custom                        |          18 | Custom Syntax           |
|          1 | Independent demand     |           2 | Minimize independent demand lateness from need date for layer |               100 | Layer                         |           1 | Layer                   |

|   Category | Category Description   |   Objective | Objective Description                                                   |   Qualifier Group | QualifierGrou p Description   |   Qualifier | Qualifier Description   |
|------------|------------------------|-------------|-------------------------------------------------------------------------|-------------------|-------------------------------|-------------|-------------------------|
|          1 | Independent demand     |           2 | Minimize independent demand lateness from need date for layer           |               121 | Custom                        |          18 | Custom Syntax           |
|          1 | Independent demand     |           3 | Plan independent demand closer to target date for layer                 |               100 | Layer                         |           1 | Layer                   |
|          1 | Independent demand     |           3 | Plan independent demand closer to target date for layer                 |               121 | Custom                        |          18 | Custom Syntax           |
|          1 | Independent demand     |           4 | Maximize demand fairshare for layer - by bucket, then band              |               100 | Layer                         |           1 | Layer                   |
|          1 | Independent demand     |           4 | Maximize demand fairshare for layer - by bucket, then band              |               121 | Custom                        |          18 | Custom Syntax           |
|          1 | Independent demand     |           5 | Minimize lateness for demand fairshare for layer - by bucket, then band |               100 | Layer                         |           1 | Layer                   |

|   Category | Category Description   |   Objective | Objective Description                                                   |   Qualifier Group | QualifierGrou p Description   | Qualifier   | Qualifier Description   |
|------------|------------------------|-------------|-------------------------------------------------------------------------|-------------------|-------------------------------|-------------|-------------------------|
|          1 | Independent demand     |           5 | Minimize lateness for demand fairshare for layer - by bucket, then band |               121 | Custom                        | 18          | Custom Syntax           |
|          1 | Independent demand     |           6 | Maximize demand satisfaction for all layers                             |               114 | None                          |             |                         |
|          1 | Independent demand     |           6 | Maximize demand satisfaction for all layers                             |               121 | Custom                        | 18          | Custom Syntax           |
|          1 | Independent demand     |           7 | Minimize lateness from need date for all layers                         |               114 | None                          |             |                         |
|          1 | Independent demand     |           7 | Minimize lateness from need date for all layers                         |               121 | Custom                        | 18          | Custom Syntax           |
|          1 | Independent demand     |           8 | Plan independent demand closer to target date for all layers            |               114 | None                          |             |                         |
|          1 | Independent demand     |           8 | Plan independent demand closer to target date for all layers            |               121 | Custom                        | 18          | Custom Syntax           |
|          2 | Safety stock target    |           9 | Respect minimum safety stock and days of coverage                       |               101 | SKU-Group                     | 2           | Group                   |

